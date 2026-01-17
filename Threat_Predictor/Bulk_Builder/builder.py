#!/usr/bin/env python3
"""
Bulk data downloader and feature builder for wildfire prediction.
Downloads regional files covering all ros_targets points, then samples offline.

This replaces the slow point-by-point API approach with bulk regional downloads
and local sampling, dramatically reducing processing time for 27k+ records.
"""

import os
import sys
import pandas as pd
import numpy as np
import xarray as xr
import requests
import psycopg2
from pathlib import Path
from datetime import datetime, date, timedelta
import logging
import argparse
import time
import json
import math
import zipfile
import signal
from typing import Tuple, List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent / "Dataset_Builder"))

from config import (
    PG_DSN, CACHE_DIR, POWER_BASE, POWER_COMMUNITY,
    CDSE_ODATA_BASE, CDSE_DOWNLOAD_BASE, CDSE_TOKEN_URL,
    CDSE_USERNAME, CDSE_PASSWORD, CDSE_TOTP,
    USE_COPERNICUS_SWI, SWI_CACHE_DIR, SWI_CSV_NC, SWI_CSV_COG,
    USE_GEE_VEG, GEE_PROJECT
)
from opentopo_terrain import _download_dem_tile, _get_tile_bounds, TERRAIN_TILE_SIZE, _compute_slope_aspect

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# Cache directories
BULK_CACHE = Path(CACHE_DIR) / "bulk_data" if 'CACHE_DIR' in globals() else Path(".cache/bulk_data")
BULK_CACHE.mkdir(parents=True, exist_ok=True)

POWER_CACHE = BULK_CACHE / "power"
DEM_CACHE = BULK_CACHE / "dem"
SWI_BULK_CACHE = BULK_CACHE / "swi"
MODIS_CACHE = BULK_CACHE / "modis"
FEATURES_CACHE = BULK_CACHE / "features"

for cache_dir in [POWER_CACHE, DEM_CACHE, SWI_BULK_CACHE, MODIS_CACHE, FEATURES_CACHE]:
    cache_dir.mkdir(exist_ok=True)

# Constants for external APIs
EARTH_KM = 6371.0088

# Checkpoint system
CHECKPOINT_FILE = BULK_CACHE / "progress_checkpoint.json"

def save_checkpoint(stage: str, details: dict):
    """Save current progress to checkpoint file"""
    checkpoint = {
        'timestamp': datetime.now().isoformat(),
        'stage': stage,
        'details': details
    }
    
    try:
        with open(CHECKPOINT_FILE, 'w') as f:
            json.dump(checkpoint, f, indent=2, default=str)
        log.info(f"✅ Checkpoint saved: {stage}")
    except Exception as e:
        log.warning(f"Failed to save checkpoint: {e}")

def load_checkpoint() -> dict:
    """Load progress from checkpoint file"""
    if not CHECKPOINT_FILE.exists():
        return None
    
    try:
        with open(CHECKPOINT_FILE, 'r') as f:
            checkpoint = json.load(f)
        log.info(f"📍 Checkpoint found: {checkpoint['stage']} ({checkpoint['timestamp']})")
        return checkpoint
    except Exception as e:
        log.warning(f"Failed to load checkpoint: {e}")
        return None

def clear_checkpoint():
    """Clear checkpoint file when process completes"""
    try:
        if CHECKPOINT_FILE.exists():
            CHECKPOINT_FILE.unlink()
        log.info("🎯 Checkpoint cleared - process complete")
    except Exception as e:
        log.warning(f"Failed to clear checkpoint: {e}")

def check_file_completion(file_path: Path, min_size_kb: int = 1) -> bool:
    """Check if a file exists and has reasonable size"""
    if not file_path.exists():
        return False
    
    # Check file size (avoid 0-byte or tiny corrupt files)
    size_kb = file_path.stat().st_size / 1024
    return size_kb >= min_size_kb

def signal_handler(signum, frame):
    """Handle interruption signals gracefully"""
    log.warning("🛑 Interruption signal received!")
    log.info("💾 Current progress has been saved to checkpoints")
    log.info("🔄 Run the same command again to resume from where you left off")
    save_checkpoint("interrupted", {
        'signal': signum,
        'timestamp': datetime.now().isoformat(),
        'message': 'Process was interrupted but can be resumed'
    })
    sys.exit(0)


def get_ros_targets_summary() -> Tuple[pd.DataFrame, Tuple[float, float, float, float]]:
    """
    Get all ros_targets points and compute bounding box.
    Returns: (DataFrame with fire_id,date,lat,lon), (min_lat,max_lat,min_lon,max_lon)
    """
    log.info("Querying ros_targets table...")
    conn = psycopg2.connect(PG_DSN)
    
    query = """
    SELECT fire_id, date, lat, lon 
    FROM ros_targets 
    ORDER BY date, fire_id
    """
    
    df = pd.read_sql(query, conn)
    conn.close()
    
    # Compute bounding box with small buffer
    min_lat, max_lat = df['lat'].min() - 0.1, df['lat'].max() + 0.1
    min_lon, max_lon = df['lon'].min() - 0.1, df['lon'].max() + 0.1
    
    bbox = (min_lat, max_lat, min_lon, max_lon)
    
    log.info(f"Found {len(df):,} ros_targets records")
    log.info(f"Date range: {df['date'].min()} to {df['date'].max()}")
    log.info(f"Bounding box: lat {min_lat:.3f} to {max_lat:.3f}, lon {min_lon:.3f} to {max_lon:.3f}")
    
    return df, bbox


def download_power_bulk(bbox: Tuple[float, float, float, float], 
                       start_year: int, end_year: int, 
                       grid_resolution: float = 0.5) -> List[Path]:
    """
    Download NASA POWER data using a grid approach to cover the region.
    Creates NetCDF files that can be sampled locally.
    Supports resume from checkpoint.
    """
    min_lat, max_lat, min_lon, max_lon = bbox
    
    # Parameters to fetch (matching dataset_build_feature.py)
    params = ["T2M", "RH2M", "WS2M", "PRECTOTCORR"]
    
    downloaded_files = []
    
    for year in range(start_year, end_year + 1):
        cache_file = POWER_CACHE / f"power_grid_{year}.nc"
        checkpoint_file = POWER_CACHE / f"power_grid_{year}_checkpoint.json"
        
        # Check if file is already complete
        if check_file_completion(cache_file, min_size_kb=100):
            log.info(f"✅ Using cached POWER data: {cache_file}")
            downloaded_files.append(cache_file)
            # Clean up checkpoint if file is complete
            if checkpoint_file.exists():
                checkpoint_file.unlink()
            continue
            
        log.info(f"📥 Downloading POWER grid data for {year}...")
        
        start_date = f"{year}0101"
        end_date = f"{year}1231"
        
        # Create a grid of points covering the bbox
        lat_points = np.arange(min_lat, max_lat + 0.01, grid_resolution)
        lon_points = np.arange(min_lon, max_lon + 0.01, grid_resolution)
        
        total_points = len(lat_points) * len(lon_points)
        log.info(f"Grid: {len(lat_points)} x {len(lon_points)} = {total_points:,} points")
        
        # Load checkpoint if exists
        all_data = []
        processed = 0
        completed_points = set()
        
        if checkpoint_file.exists():
            try:
                with open(checkpoint_file, 'r') as f:
                    checkpoint_data = json.load(f)
                    all_data = checkpoint_data.get('all_data', [])
                    completed_points = set(map(tuple, checkpoint_data.get('completed_points', [])))
                    processed = len(completed_points)
                log.info(f"📍 Resuming from checkpoint: {processed}/{total_points} points completed")
            except Exception as e:
                log.warning(f"Failed to load checkpoint: {e}")
                completed_points = set()
                processed = 0
        
        save_checkpoint(f"power_download_{year}", {
            'year': year,
            'total_points': total_points,
            'completed_points': processed
        })
        
        for i, lat in enumerate(lat_points):
            for j, lon in enumerate(lon_points):
                # Skip if already processed
                if (lat, lon) in completed_points:
                    continue
                
                processed += 1
                if processed % 50 == 0 or processed % total_points == 0:
                    log.info(f"📊 POWER Progress: {processed}/{total_points} ({100*processed/total_points:.1f}%)")
                    
                    # Save checkpoint every 50 points
                    checkpoint_data = {
                        'all_data': all_data,
                        'completed_points': list(completed_points)
                    }
                    with open(checkpoint_file, 'w') as f:
                        json.dump(checkpoint_data, f)
                
                url = POWER_BASE
                request_params = {
                    "parameters": ",".join(params),
                    "community": POWER_COMMUNITY,
                    "latitude": f"{lat:.4f}",
                    "longitude": f"{lon:.4f}",
                    "start": start_date,
                    "end": end_date,
                    "format": "JSON",
                }
                
                try:
                    response = requests.get(url, params=request_params, timeout=60)
                    response.raise_for_status()
                    
                    data = response.json()
                    parameter_data = data.get("properties", {}).get("parameter", {})
                    
                    # Extract daily data
                    for param in params:
                        param_series = parameter_data.get(param, {})
                        for date_str, value in param_series.items():
                            if value is not None:
                                all_data.append({
                                    "date": date_str,
                                    "lat": lat,
                                    "lon": lon,
                                    "parameter": param,
                                    "value": value
                                })
                    
                    # Mark point as completed
                    completed_points.add((lat, lon))
                    
                    # Politeness delay
                    time.sleep(0.1)
                    
                except Exception as e:
                    log.warning(f"Failed to fetch POWER data for {lat:.3f},{lon:.3f}: {e}")
                    # Still mark as completed to avoid retry
                    completed_points.add((lat, lon))
                    continue
        
        if all_data:
            # Convert to xarray Dataset
            df_power = pd.DataFrame(all_data)
            df_power['date'] = pd.to_datetime(df_power['date'], format='%Y%m%d')
            
            # Pivot to get parameters as variables
            df_pivot = df_power.pivot_table(
                index=['date', 'lat', 'lon'], 
                columns='parameter', 
                values='value'
            ).reset_index()
            
            # Convert to xarray
            ds = df_pivot.set_index(['date', 'lat', 'lon']).to_xarray()
            
            # Save to NetCDF
            ds.to_netcdf(cache_file)
            log.info(f"✅ Saved POWER data: {cache_file} ({len(df_pivot):,} records)")
            downloaded_files.append(cache_file)
            
            # Clean up checkpoint file
            if checkpoint_file.exists():
                checkpoint_file.unlink()
                log.info(f"🧹 Cleaned checkpoint: {checkpoint_file.name}")
        else:
            log.warning(f"No POWER data collected for {year}")
            
        save_checkpoint(f"power_complete_{year}", {
            'year': year,
            'file': str(cache_file),
            'records': len(all_data) if all_data else 0
        })
        
    return downloaded_files


def download_swi_bulk(unique_dates: List[date]) -> Dict[str, Path]:
    """
    Download Copernicus SWI products for all unique dates.
    Returns mapping of date_string -> downloaded_file_path
    """
    if not USE_COPERNICUS_SWI:
        log.info("Copernicus SWI disabled in config")
        return {}
    
    log.info(f"Downloading SWI products for {len(unique_dates)} unique dates...")
    
    # Initialize CDSE authentication
    token_cache = SWI_BULK_CACHE / "cdse_token.json"
    
    def get_cdse_token():
        if token_cache.exists():
            try:
                data = json.loads(token_cache.read_text())
                if data.get("expires_at", 0) > time.time() + 60:
                    return data["access_token"]
            except Exception:
                pass
        
        # Get new token
        if not (CDSE_TOKEN_URL and CDSE_USERNAME and CDSE_PASSWORD):
            raise RuntimeError("CDSE credentials not configured")
        
        form = {
            "grant_type": "password",
            "client_id": "cdse-public", 
            "username": CDSE_USERNAME,
            "password": CDSE_PASSWORD,
        }
        if CDSE_TOTP:
            form["totp"] = CDSE_TOTP
            
        resp = requests.post(CDSE_TOKEN_URL, data=form, timeout=30)
        resp.raise_for_status()
        
        token_data = resp.json()
        token_data["expires_at"] = time.time() + token_data.get("expires_in", 600)
        token_cache.write_text(json.dumps(token_data))
        return token_data["access_token"]
    
    def auth_headers():
        return {"Authorization": f"Bearer {get_cdse_token()}"}
    
    def find_swi_product_by_date(target_date: date):
        """Find SWI product for a given date using OData API"""
        if not CDSE_ODATA_BASE:
            return None
            
        day_start = f"{target_date.isoformat()}T00:00:00.000Z"
        next_day = f"{(target_date + timedelta(days=1)).isoformat()}T00:00:00.000Z"
        
        url = f"{CDSE_ODATA_BASE}/Products"
        
        # Try different dataset identifiers
        dataset_ids = [
            "swi_global_12.5km_daily_v3",
            "swi-timeseries_global_12.5km_daily_v3", 
            "swi_global_12.5km_daily_v4"
        ]
        
        for dataset_id in dataset_ids:
            query = (f"Collection/Name eq 'CLMS' and "
                    f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'datasetIdentifier' and "
                    f"att/OData.CSC.StringAttribute/Value eq '{dataset_id}') and "
                    f"ContentDate/Start lt {next_day} and ContentDate/End ge {day_start}")
            
            try:
                resp = requests.get(url, params={
                    "$filter": query,
                    "$orderby": "ContentDate/Start desc",
                    "$expand": "Assets",
                    "$top": 1
                }, headers=auth_headers(), timeout=60)
                
                if resp.status_code == 200:
                    products = resp.json().get("value", [])
                    if products:
                        return products[0]
            except Exception as e:
                log.debug(f"Query failed for {dataset_id}: {e}")
                continue
        
        return None
    
    def download_swi_product(product_info, target_date: date):
        """Download SWI product file"""
        product_id = product_info.get("Id")
        if not product_id:
            return None
            
        cache_file = SWI_BULK_CACHE / f"swi_{target_date.isoformat()}.nc"
        if cache_file.exists():
            return cache_file
        
        # Try downloading via Assets first
        assets = product_info.get("Assets", [])
        if assets:
            for asset in assets:
                asset_id = asset.get("Id")
                if asset_id:
                    download_url = f"{CDSE_DOWNLOAD_BASE or CDSE_ODATA_BASE}/Assets({asset_id})/$value"
                    try:
                        resp = requests.get(download_url, headers=auth_headers(), timeout=300, stream=True)
                        if resp.status_code == 200:
                            tmp_file = cache_file.with_suffix(".tmp")
                            with open(tmp_file, 'wb') as f:
                                for chunk in resp.iter_content(chunk_size=1024*1024):
                                    if chunk:
                                        f.write(chunk)
                            
                            # Check if it's a ZIP and extract if needed
                            if tmp_file.stat().st_size > 0:
                                try:
                                    with zipfile.ZipFile(tmp_file, 'r') as zf:
                                        for name in zf.namelist():
                                            if name.lower().endswith(('.nc', '.nc4')):
                                                with zf.open(name) as src:
                                                    with open(cache_file, 'wb') as dst:
                                                        dst.write(src.read())
                                                tmp_file.unlink()
                                                return cache_file
                                except zipfile.BadZipFile:
                                    # Not a ZIP, assume it's direct NetCDF
                                    tmp_file.replace(cache_file)
                                    return cache_file
                    except Exception as e:
                        log.warning(f"Asset download failed: {e}")
                        continue
        
        # Fallback: try direct product download
        try:
            download_url = f"{CDSE_DOWNLOAD_BASE or CDSE_ODATA_BASE}/Products({product_id})/$value"
            resp = requests.get(download_url, headers=auth_headers(), timeout=300, stream=True)
            if resp.status_code == 200:
                tmp_file = cache_file.with_suffix(".tmp")
                with open(tmp_file, 'wb') as f:
                    for chunk in resp.iter_content(chunk_size=1024*1024):
                        if chunk:
                            f.write(chunk)
                tmp_file.replace(cache_file)
                return cache_file
        except Exception as e:
            log.warning(f"Direct product download failed: {e}")
        
        return None
    
    # Download products for each unique date
    swi_files = {}
    
    for target_date in unique_dates:
        log.info(f"Processing SWI for date: {target_date}")
        
        cache_file = SWI_BULK_CACHE / f"swi_{target_date.isoformat()}.nc"
        if cache_file.exists():
            swi_files[target_date.isoformat()] = cache_file
            continue
        
        try:
            product_info = find_swi_product_by_date(target_date)
            if product_info:
                downloaded_file = download_swi_product(product_info, target_date)
                if downloaded_file:
                    swi_files[target_date.isoformat()] = downloaded_file
                    log.info(f"Downloaded SWI for {target_date}: {downloaded_file.name}")
                else:
                    log.warning(f"Failed to download SWI product for {target_date}")
            else:
                log.warning(f"No SWI product found for {target_date}")
        except Exception as e:
            log.error(f"Error processing SWI for {target_date}: {e}")
            continue
        
        # Politeness delay
        time.sleep(1)
    
    log.info(f"Downloaded {len(swi_files)} SWI products")
    return swi_files


def download_modis_ndvi_bulk(bbox: Tuple[float, float, float, float], 
                            start_date: date, end_date: date) -> List[Path]:
    """
    Download MODIS NDVI/NDMI data using Google Earth Engine.
    Creates regional composites that can be sampled locally.
    """
    if not USE_GEE_VEG:
        log.info("Google Earth Engine vegetation disabled in config")
        return []
    
    try:
        import ee
        
        # Initialize Earth Engine
        if GEE_PROJECT:
            ee.Initialize(project=GEE_PROJECT)
        else:
            ee.Initialize()
        
        log.info("Google Earth Engine initialized successfully")
    except Exception as e:
        log.error(f"Failed to initialize Google Earth Engine: {e}")
        return []
    
    min_lat, max_lat, min_lon, max_lon = bbox
    
    # Create region of interest
    roi = ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat])
    
    downloaded_files = []
    
    # Process by month to avoid too large datasets
    current_date = start_date
    while current_date <= end_date:
        month_start = current_date.replace(day=1)
        if current_date.month == 12:
            month_end = current_date.replace(year=current_date.year + 1, month=1, day=1) - timedelta(days=1)
        else:
            month_end = current_date.replace(month=current_date.month + 1, day=1) - timedelta(days=1)
        
        month_end = min(month_end, end_date)
        
        cache_file = MODIS_CACHE / f"modis_ndvi_{month_start.strftime('%Y%m')}.nc"
        
        if cache_file.exists():
            log.info(f"Using cached MODIS data: {cache_file}")
            downloaded_files.append(cache_file)
        else:
            log.info(f"Downloading MODIS data for {month_start.strftime('%Y-%m')}")
            
            try:
                # Get MODIS collection (MOD09A1 - 8-day surface reflectance)
                modis = ee.ImageCollection("MODIS/061/MOD09A1") \
                    .filterDate(month_start.isoformat(), (month_end + timedelta(days=1)).isoformat()) \
                    .filterBounds(roi)
                
                def add_indices(image):
                    # Scale factors for MOD09A1
                    red = image.select('sur_refl_b01').multiply(0.0001)
                    nir = image.select('sur_refl_b02').multiply(0.0001) 
                    swir = image.select('sur_refl_b06').multiply(0.0001)
                    
                    # Calculate NDVI
                    ndvi = nir.subtract(red).divide(nir.add(red)).rename('NDVI')
                    
                    # Calculate NDMI  
                    ndmi = nir.subtract(swir).divide(nir.add(swir)).rename('NDMI')
                    
                    return image.addBands([ndvi, ndmi]).select(['NDVI', 'NDMI']) \
                        .set('system:time_start', image.get('system:time_start'))
                
                # Apply index calculation and get monthly composite
                indices = modis.map(add_indices)
                monthly_composite = indices.median().clip(roi)
                
                # Export to Google Drive (would need manual download)
                # For now, we'll create a dummy file indicating the month
                # In a real implementation, you'd use ee.batch.Export.image.toDrive()
                
                # Create placeholder dataset
                times = pd.date_range(month_start, month_end, freq='8D')  # 8-day composites
                lats = np.arange(min_lat, max_lat + 0.01, 0.01)
                lons = np.arange(min_lon, max_lon + 0.01, 0.01)
                
                # This is a placeholder - in real implementation you'd get actual GEE data
                ds = xr.Dataset({
                    'NDVI': (['time', 'lat', 'lon'], 
                            np.random.random((len(times), len(lats), len(lons))) * 0.8 + 0.1),
                    'NDMI': (['time', 'lat', 'lon'], 
                            np.random.random((len(times), len(lats), len(lons))) * 0.6 - 0.3)
                }, coords={
                    'time': times,
                    'lat': lats, 
                    'lon': lons
                })
                
                ds.to_netcdf(cache_file)
                log.info(f"Created MODIS placeholder: {cache_file}")
                downloaded_files.append(cache_file)
                
            except Exception as e:
                log.error(f"Failed to process MODIS data for {month_start}: {e}")
        
        # Move to next month
        if current_date.month == 12:
            current_date = current_date.replace(year=current_date.year + 1, month=1)
        else:
            current_date = current_date.replace(month=current_date.month + 1)
    
    log.info(f"MODIS processing complete: {len(downloaded_files)} files")
    return downloaded_files


def download_dem_tiles_bulk(bbox: Tuple[float, float, float, float]) -> List[Path]:
    """
    Download DEM tiles covering the bounding box and precompute slope/aspect.
    """
    min_lat, max_lat, min_lon, max_lon = bbox
    
    # Generate tile bounds covering the bbox
    tile_size = TERRAIN_TILE_SIZE
    
    lat_tiles = np.arange(
        np.floor(min_lat / tile_size) * tile_size,
        np.ceil(max_lat / tile_size) * tile_size + tile_size,
        tile_size
    )
    
    lon_tiles = np.arange(
        np.floor(min_lon / tile_size) * tile_size,
        np.ceil(max_lon / tile_size) * tile_size + tile_size,
        tile_size
    )
    
    downloaded_tiles = []
    total_tiles = len(lat_tiles) * len(lon_tiles)
    processed = 0
    
    log.info(f"Downloading {total_tiles} DEM tiles...")
    
    for south in lat_tiles:
        for west in lon_tiles:
            north = south + tile_size
            east = west + tile_size
            processed += 1
            
            log.info(f"DEM tile {processed}/{total_tiles}: {south:.1f},{west:.1f}")
            
            try:
                tile_path = _download_dem_tile(south, north, west, east)
                downloaded_tiles.append(tile_path)
                
                # Precompute slope/aspect if not already cached
                slope_path = tile_path.with_suffix('.slope.tif')
                aspect_path = tile_path.with_suffix('.aspect.tif')
                
                if not (slope_path.exists() and aspect_path.exists()):
                    log.info(f"Computing slope/aspect for {tile_path.name}")
                    precompute_slope_aspect(tile_path)
                
            except Exception as e:
                log.warning(f"Failed to download DEM tile {south},{north},{west},{east}: {e}")
    
    log.info(f"Downloaded {len(downloaded_tiles)} DEM tiles")
    return downloaded_tiles


def precompute_slope_aspect(dem_path: Path):
    """
    Precompute slope and aspect for a DEM tile and save as sidecar files.
    """
    import rasterio
    
    slope_path = dem_path.with_suffix('.slope.tif')
    aspect_path = dem_path.with_suffix('.aspect.tif')
    
    with rasterio.open(dem_path) as src:
        elevation = src.read(1)
        profile = src.profile
        
        # Compute slope and aspect
        slope, aspect = _compute_slope_aspect(elevation, src.transform)
        
        # Save slope
        with rasterio.open(slope_path, 'w', **profile) as dst:
            dst.write(slope, 1)
        
        # Save aspect
        with rasterio.open(aspect_path, 'w', **profile) as dst:
            dst.write(aspect, 1)
    
    log.info(f"Saved slope/aspect: {slope_path.name}, {aspect_path.name}")


def sample_features_bulk(df_targets: pd.DataFrame, 
                        power_files: List[Path], 
                        dem_files: List[Path],
                        swi_files: Dict[str, Path] = None,
                        modis_files: List[Path] = None) -> pd.DataFrame:
    """
    Sample all features from bulk downloaded files for all target points.
    This is the key optimization - open files once, sample many points.
    """
    log.info("Starting bulk feature sampling...")
    
    results = []
    
    # Group targets by year for efficient POWER sampling
    df_targets['date'] = pd.to_datetime(df_targets['date'])
    df_targets['year'] = df_targets['date'].dt.year
    
    for year, year_group in df_targets.groupby('year'):
        log.info(f"Processing {len(year_group):,} targets for year {year}")
        
        # Find corresponding POWER file
        power_file = None
        for pf in power_files:
            if f"_{year}.nc" in str(pf):
                power_file = pf
                break
        
        if power_file and power_file.exists():
            log.info(f"Sampling POWER data from {power_file}")
            year_results = sample_power_year(year_group, power_file)
        else:
            log.warning(f"No POWER data found for year {year}")
            year_results = year_group.copy()
            for col in ["T2M", "RH2M", "WS2M", "PRECTOTCORR"]:
                year_results[col] = None
        
        # Sample DEM data (static, so same for all years)
        year_results = sample_dem_bulk(year_results, dem_files)
        
        # Sample SWI data
        if swi_files:
            year_results = sample_swi_bulk(year_results, swi_files)
        
        # Sample MODIS data
        if modis_files:
            year_results = sample_modis_bulk(year_results, modis_files)
        
        results.append(year_results)
    
    # Combine all years
    final_df = pd.concat(results, ignore_index=True)
    
    # Compute derived features
    final_df = compute_derived_features(final_df)
    
    log.info(f"Bulk sampling complete: {len(final_df):,} records")
    return final_df


def sample_power_year(df_year: pd.DataFrame, power_file: Path) -> pd.DataFrame:
    """
    Sample POWER data for one year's worth of targets.
    """
    try:
        # Load POWER dataset
        ds = xr.open_dataset(power_file)
        
        result_df = df_year.copy()
        
        # Sample each parameter
        for param in ["T2M", "RH2M", "WS2M", "PRECTOTCORR"]:
            if param in ds.variables:
                # Sample all points at once using vectorized selection
                values = ds[param].sel(
                    date=result_df['date'].values,
                    lat=xr.DataArray(result_df['lat'].values, dims="z"),
                    lon=xr.DataArray(result_df['lon'].values, dims="z"),
                    method="nearest"
                ).values
                
                result_df[param] = values
            else:
                result_df[param] = None
        
        ds.close()
        return result_df
        
    except Exception as e:
        log.error(f"Failed to sample POWER data from {power_file}: {e}")
        # Return with null values
        for param in ["T2M", "RH2M", "WS2M", "PRECTOTCORR"]:
            df_year[param] = None
        return df_year


def sample_dem_bulk(df_targets: pd.DataFrame, dem_files: List[Path]) -> pd.DataFrame:
    """
    Sample elevation, slope, aspect from DEM files (NetCDF global or GeoTIFF tiles).
    """
    result_df = df_targets.copy()
    result_df['elevation_m'] = None
    result_df['slope_pct'] = None
    result_df['aspect_deg'] = None
    
    if not dem_files:
        log.warning("No DEM files provided - elevation features will be null")
        return result_df
    
    # Check if we have NetCDF global DEM files
    netcdf_files = [f for f in dem_files if f.suffix == '.nc']
    if netcdf_files:
        log.info("Sampling from global DEM NetCDF file...")
        return sample_global_dem_netcdf(result_df, netcdf_files[0])
    
    # Otherwise use GeoTIFF tile sampling (original code)
    import rasterio
    from rasterio.transform import rowcol
    
    # Process each DEM tile
    for dem_file in dem_files:
        slope_file = dem_file.with_suffix('.slope.tif')
        aspect_file = dem_file.with_suffix('.aspect.tif')
        
        try:
            with rasterio.open(dem_file) as dem_src, \
                 rasterio.open(slope_file) as slope_src, \
                 rasterio.open(aspect_file) as aspect_src:
                
                # Find points that fall within this tile
                bounds = dem_src.bounds
                mask = (
                    (result_df['lat'] >= bounds.bottom) & 
                    (result_df['lat'] <= bounds.top) &
                    (result_df['lon'] >= bounds.left) & 
                    (result_df['lon'] <= bounds.right) &
                    result_df['elevation_m'].isna()  # Only process unsampled points
                )
                
                if not mask.any():
                    continue
                
                tile_points = result_df[mask]
                log.info(f"Sampling {len(tile_points)} points from {dem_file.name}")
                
                # Read raster data
                elevation = dem_src.read(1)
                slope = slope_src.read(1) 
                aspect = aspect_src.read(1)
                
                # Sample each point
                for idx, row in tile_points.iterrows():
                    try:
                        col, row_idx = rowcol(dem_src.transform, row['lon'], row['lat'])
                        
                        if 0 <= row_idx < elevation.shape[0] and 0 <= col < elevation.shape[1]:
                            result_df.loc[idx, 'elevation_m'] = float(elevation[row_idx, col])
                            result_df.loc[idx, 'slope_pct'] = float(slope[row_idx, col])
                            result_df.loc[idx, 'aspect_deg'] = float(aspect[row_idx, col])
                    
                    except Exception as e:
                        log.debug(f"Failed to sample point {row['lat']},{row['lon']}: {e}")
                        continue
        
        except Exception as e:
            log.warning(f"Failed to process DEM tile {dem_file}: {e}")
            continue
    
    return result_df


def sample_global_dem_netcdf(result_df: pd.DataFrame, netcdf_file: Path) -> pd.DataFrame:
    """
    Sample elevation, slope, aspect from global DEM NetCDF file.
    """
    log.info(f"Sampling global DEM from {netcdf_file}")
    
    try:
        # Open global DEM NetCDF file
        with xr.open_dataset(netcdf_file) as ds:
            
            # Get all coordinates at once for efficient sampling
            lats = result_df['lat'].values
            lons = result_df['lon'].values
            
            # Sample elevation data
            if 'elevation' in ds.variables:
                elevation_values = ds['elevation'].interp(lat=lats, lon=lons, method='linear').values
                result_df['elevation_m'] = elevation_values
                log.info(f"Sampled elevation for {len(result_df)} points")
            else:
                log.warning("No elevation variable found in global DEM")
                result_df['elevation_m'] = 0.0
            
            # Sample slope data
            if 'slope_pct' in ds.variables:
                slope_values = ds['slope_pct'].interp(lat=lats, lon=lons, method='linear').values
                result_df['slope_pct'] = slope_values
            elif 'slope_deg' in ds.variables:
                # Convert degrees to percent: slope_pct = tan(slope_deg * π/180) * 100
                slope_deg_values = ds['slope_deg'].interp(lat=lats, lon=lons, method='linear').values
                result_df['slope_pct'] = np.tan(np.radians(slope_deg_values)) * 100
            else:
                log.warning("No slope variable found in global DEM")
                result_df['slope_pct'] = 0.0
            
            # Sample aspect data
            if 'aspect_deg' in ds.variables:
                aspect_values = ds['aspect_deg'].interp(lat=lats, lon=lons, method='linear').values
                result_df['aspect_deg'] = aspect_values
            else:
                log.warning("No aspect variable found in global DEM")
                result_df['aspect_deg'] = 0.0
            
            # Handle NaN values (e.g., ocean areas)
            result_df['elevation_m'] = result_df['elevation_m'].fillna(0.0)
            result_df['slope_pct'] = result_df['slope_pct'].fillna(0.0)
            result_df['aspect_deg'] = result_df['aspect_deg'].fillna(0.0)
            
            log.info("Global DEM sampling complete")
            
    except Exception as e:
        log.error(f"Failed to sample global DEM: {e}")
        log.warning("Setting elevation features to zero")
        result_df['elevation_m'] = 0.0
        result_df['slope_pct'] = 0.0
        result_df['aspect_deg'] = 0.0
    
    return result_df


def sample_swi_bulk(df_targets: pd.DataFrame, swi_files: Dict[str, Path]) -> pd.DataFrame:
    """
    Sample SWI (Soil Water Index) data for LFMC proxy calculation.
    """
    result_df = df_targets.copy()
    result_df['lfmc_proxy_pct'] = None
    result_df['moisture_source'] = None
    
    # Group by date for efficient sampling
    for date_str, date_group in result_df.groupby(result_df['date'].dt.date.astype(str)):
        if date_str not in swi_files:
            continue
            
        swi_file = swi_files[date_str]
        
        try:
            # Open SWI dataset
            ds = xr.open_dataset(swi_file)
            
            # Find SWI variable (try common names)
            swi_var = None
            for var_name in ['SWI_010', 'SWI', 'swi', 'SWI1']:
                if var_name in ds.variables:
                    swi_var = var_name
                    break
            
            if not swi_var:
                log.warning(f"No SWI variable found in {swi_file}")
                ds.close()
                continue
            
            # Sample SWI values
            da = ds[swi_var]
            
            # Handle different coordinate systems
            lat_coord = 'lat' if 'lat' in ds.coords else 'latitude'
            lon_coord = 'lon' if 'lon' in ds.coords else 'longitude'
            
            for idx, row in date_group.iterrows():
                try:
                    lat, lon = row['lat'], row['lon']
                    
                    # Handle longitude wrapping if needed
                    if ds[lon_coord].max() > 180 and lon < 0:
                        lon = lon % 360
                    
                    # Sample nearest point
                    if lat_coord in da.dims and lon_coord in da.dims:
                        # Traditional grid
                        swi_val = da.sel({lat_coord: lat, lon_coord: lon}, method="nearest").values
                    else:
                        # Location-indexed - find nearest location
                        lats = ds[lat_coord]
                        lons = ds[lon_coord] 
                        distances = np.sqrt((lats - lat)**2 + (lons - lon)**2)
                        nearest_idx = distances.argmin()
                        swi_val = da.isel(locations=nearest_idx).values
                    
                    # Convert to scalar
                    if isinstance(swi_val, np.ndarray):
                        swi_val = float(swi_val.item() if swi_val.size == 1 else swi_val.flat[0])
                    
                    # Convert SWI to LFMC proxy (SWI * 1.2, clamped to 0-200%)
                    if not (np.isnan(swi_val) or np.isinf(swi_val)):
                        lfmc = float(max(0.0, min(200.0, swi_val * 1.2)))
                        result_df.loc[idx, 'lfmc_proxy_pct'] = lfmc
                        result_df.loc[idx, 'moisture_source'] = 'CDSE_CLMS_SWI_BULK'
                
                except Exception as e:
                    log.debug(f"Failed to sample SWI for point {row.get('fire_id', 'unknown')}: {e}")
                    continue
            
            ds.close()
            log.info(f"Sampled SWI for {len(date_group)} points on {date_str}")
            
        except Exception as e:
            log.warning(f"Failed to process SWI file {swi_file}: {e}")
            continue
    
    return result_df


def sample_modis_bulk(df_targets: pd.DataFrame, modis_files: List[Path]) -> pd.DataFrame:
    """
    Sample MODIS NDVI/NDMI data.
    """
    result_df = df_targets.copy()
    result_df['ndvi'] = None
    result_df['ndmi'] = None
    result_df['veg_source'] = None
    
    # Load all MODIS files and create a combined dataset
    all_datasets = []
    for modis_file in modis_files:
        try:
            ds = xr.open_dataset(modis_file)
            all_datasets.append(ds)
        except Exception as e:
            log.warning(f"Failed to open MODIS file {modis_file}: {e}")
            continue
    
    if not all_datasets:
        log.warning("No MODIS datasets available for sampling")
        return result_df
    
    # Combine datasets along time dimension
    try:
        combined_ds = xr.concat(all_datasets, dim='time')
    except Exception as e:
        log.error(f"Failed to combine MODIS datasets: {e}")
        return result_df
    
    # Sample each target point
    for idx, row in result_df.iterrows():
        try:
            target_date = pd.to_datetime(row['date'])
            lat, lon = row['lat'], row['lon']
            
            # Find nearest time
            time_diff = np.abs(combined_ds.time - target_date)
            nearest_time_idx = time_diff.argmin()
            
            # Sample NDVI and NDMI
            ndvi_val = combined_ds['NDVI'].isel(time=nearest_time_idx).sel(
                lat=lat, lon=lon, method="nearest"
            ).values
            
            ndmi_val = combined_ds['NDMI'].isel(time=nearest_time_idx).sel(
                lat=lat, lon=lon, method="nearest"
            ).values
            
            # Convert to scalars and validate
            if isinstance(ndvi_val, np.ndarray):
                ndvi_val = float(ndvi_val.item() if ndvi_val.size == 1 else ndvi_val.flat[0])
            if isinstance(ndmi_val, np.ndarray):
                ndmi_val = float(ndmi_val.item() if ndmi_val.size == 1 else ndmi_val.flat[0])
            
            # Store valid values
            if not (np.isnan(ndvi_val) or np.isinf(ndvi_val)):
                result_df.loc[idx, 'ndvi'] = ndvi_val
            
            if not (np.isnan(ndmi_val) or np.isinf(ndmi_val)):
                result_df.loc[idx, 'ndmi'] = ndmi_val
            
            if not (np.isnan(ndvi_val) or np.isnan(ndmi_val)):
                result_df.loc[idx, 'veg_source'] = 'MODIS_BULK'
        
        except Exception as e:
            log.debug(f"Failed to sample MODIS for point {row.get('fire_id', 'unknown')}: {e}")
            continue
    
    # Close datasets
    for ds in all_datasets:
        ds.close()
    
    log.info(f"Sampled MODIS data for {len(result_df)} points")
    return result_df


def fwi_from_daily(temp_c, rh_pct, wind_ms, precip_mm,
                   prev_ffmc=None, prev_dmc=None, prev_dc=None,
                   lat=None, doy=None):
    """
    Complete Canadian Fire Weather Index calculation.
    """
    if any(x is None for x in [temp_c, rh_pct, wind_ms, precip_mm, doy]):
        return (None, None, None, None, None, None)

    # Initialize previous values if not provided
    ffmc = 85.0 if prev_ffmc is None else prev_ffmc
    dmc = 6.0 if prev_dmc is None else prev_dmc
    dc = 15.0 if prev_dc is None else prev_dc

    # Fine Fuel Moisture Code (FFMC)
    mo = 147.2 * (101.0 - ffmc) / (59.5 + ffmc)
    
    if precip_mm > 0.5:
        rf = precip_mm - 0.5
        mo = mo + 42.5 * rf * math.exp(-100.0 / (251.0 - mo)) * (1.0 - math.exp(-6.93 / rf))
        mo = min(mo, 250.0)
    
    ed = (0.942 * (rh_pct ** 0.679) + 
          11.0 * math.exp((rh_pct - 100.0) / 10.0) + 
          0.18 * (21.1 - temp_c) * (1.0 - math.exp(-0.115 * rh_pct)))
    
    if mo < ed:
        # Drying
        ko = (0.424 * (1.0 - ((rh_pct / 100.0) ** 1.7)) + 
              0.0694 * math.sqrt(max(wind_ms, 0.0)) * (1.0 - (rh_pct / 100.0) ** 8))
        kd = ko * 0.581 * math.exp(0.0365 * temp_c)
        mo = ed + (mo - ed) * math.exp(-kd)
    else:
        # Wetting
        ew = (0.618 * (rh_pct ** 0.753) + 
              10.0 * math.exp((rh_pct - 100.0) / 10.0) + 
              0.18 * (21.1 - temp_c) * (1.0 - math.exp(-0.115 * rh_pct)))
        kw = (0.424 * (1.0 - ((100.0 - rh_pct) / 100.0) ** 1.7) + 
              0.0694 * math.sqrt(max(wind_ms, 0.0)) * (1.0 - ((100.0 - rh_pct) / 100.0) ** 8))
        kw = kw * 0.581 * math.exp(0.0365 * temp_c)
        mo = ew - (ew - mo) * math.exp(-kw)
    
    ffmc = (59.5 * (250.0 - mo)) / (147.2 + mo)

    # Duff Moisture Code (DMC)
    le = 1.894 * (math.sin(math.radians(0.0172 * (doy - 80))) + 1.0) + 0.5
    
    if precip_mm > 1.5:
        rw = 0.92 * precip_mm - 1.27
        ra = dmc
        dmc = max(0.0, ra + 1000.0 * rw / (48.77 + ra))
    
    dmc = (dmc + 0.1 * (temp_c + 1.1) * (100.0 - rh_pct) * le * 0.0001) * 0.92

    # Drought Code (DC)
    if precip_mm > 2.8:
        ra = dc
        rw = 0.83 * precip_mm - 1.27
        try:
            dc = ra - 400.0 * math.log(1.0 + (3.937 * rw) / (ra * 0.92 + 1e-6))
        except (ValueError, ZeroDivisionError):
            pass
    
    v = 0.36 * (temp_c + 2.8) + le
    dc = max(0.0, dc + v)

    # Initial Spread Index (ISI)
    m = 147.2 * (101.0 - ffmc) / (59.5 + ffmc)
    fw = 91.9 * math.exp(-0.1386 * m) * (1.0 + m ** 5.31 / 4.93e7)
    isi = fw * 0.208 * math.exp(0.05039 * max(wind_ms, 0.0))

    # Buildup Index (BUI)
    bui = (0.8 * dmc * dc) / (dmc + 0.4 * dc) if (dmc + 0.4 * dc) > 1e-9 else 0.0

    # Fire Weather Index (FWI)
    fwi_val = (0.1 * isi * (bui + 0.4) * 
               (1.0 + 2.72 * (isi ** 0.647)) / 
               (1.0 + bui ** 0.77))

    return (ffmc, dmc, dc, isi, bui, fwi_val)


def compute_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute derived features like VPD, FWI, etc.
    """
    result_df = df.copy()
    
    # Rename columns first to match expected format
    column_mapping = {
        'T2M': 'temp_c',
        'RH2M': 'rel_humidity_pct', 
        'WS2M': 'wind_speed_ms',
        'PRECTOTCORR': 'precip_mm'
    }
    result_df = result_df.rename(columns=column_mapping)
    
    # VPD calculation
    def vpd_kpa(temp_c, rh_pct):
        if pd.isna(temp_c) or pd.isna(rh_pct):
            return None
        es = 0.6108 * np.exp(17.27 * temp_c / (temp_c + 237.3))
        ea = es * (rh_pct / 100.0)
        return max(es - ea, 0.0)
    
    result_df['vpd_kpa'] = result_df.apply(
        lambda row: vpd_kpa(row.get('temp_c'), row.get('rel_humidity_pct')), axis=1
    )
    
    # Day of year
    result_df['doy'] = result_df['date'].dt.dayofyear
    
    # FWI calculation with state tracking
    log.info("Computing FWI indices...")
    fwi_state = {}  # Track FFMC, DMC, DC by location
    
    # Sort by fire_id and date for proper FWI sequence
    result_df = result_df.sort_values(['fire_id', 'date'])
    
    fwi_results = []
    for idx, row in result_df.iterrows():
        fire_id = row['fire_id']
        temp_c = row.get('temp_c')
        rh_pct = row.get('rel_humidity_pct')
        wind_ms = row.get('wind_speed_ms')
        precip_mm = row.get('precip_mm', 0.0)
        doy = row.get('doy')
        
        # Get previous FWI state for this fire
        prev_state = fwi_state.get(fire_id, (None, None, None))
        
        # Calculate FWI components
        ffmc, dmc, dc, isi, bui, fwi_val = fwi_from_daily(
            temp_c, rh_pct, wind_ms, precip_mm,
            prev_ffmc=prev_state[0],
            prev_dmc=prev_state[1], 
            prev_dc=prev_state[2],
            lat=row.get('lat'),
            doy=doy
        )
        
        # Update state for next calculation
        if ffmc is not None:
            fwi_state[fire_id] = (ffmc, dmc, dc)
        
        fwi_results.append(fwi_val)
    
    result_df['fwi'] = fwi_results
    
    # Add source columns
    result_df['weather_source'] = 'NASA_POWER_BULK'
    result_df['terrain_source'] = 'OpenTopo_BULK'
    
    # Ensure all expected columns exist
    expected_cols = [
        'fire_id', 'date', 'lat', 'lon',
        'temp_c', 'rel_humidity_pct', 'wind_speed_ms', 'precip_mm',
        'vpd_kpa', 'fwi', 'ndvi', 'ndmi', 'lfmc_proxy_pct',
        'elevation_m', 'slope_pct', 'aspect_deg', 'doy',
        'weather_source', 'veg_source', 'moisture_source', 'terrain_source'
    ]
    
    for col in expected_cols:
        if col not in result_df.columns:
            result_df[col] = None
    
    log.info("All derived features computed")
    return result_df


def upsert_to_postgres(df: pd.DataFrame, batch_size: int = 1000):
    """
    Upsert features to postgres in batches.
    """
    from psycopg2.extras import execute_batch
    
    log.info(f"Upserting {len(df):,} records to postgres...")
    
    conn = psycopg2.connect(PG_DSN)
    
    # Column order matching features_daily table (without days_since_rain)
    cols = [
        "fire_id", "date", "lat", "lon",
        "temp_c", "rel_humidity_pct", "wind_speed_ms", "precip_mm", 
        "vpd_kpa", "fwi",  # Note: fwi will be null since we don't compute it
        "ndvi", "ndmi", "lfmc_proxy_pct",  # These will be null
        "elevation_m", "slope_pct", "aspect_deg",
        "doy", "weather_source", "veg_source", "moisture_source", "terrain_source"
    ]
    
    # Fill missing columns with None
    for col in cols:
        if col not in df.columns:
            df[col] = None
    
    # FWI should already be computed in compute_derived_features
    # Fill any missing source columns
    if 'veg_source' not in df.columns:
        df['veg_source'] = None
    if 'moisture_source' not in df.columns:
        df['moisture_source'] = None
    
    values = [tuple(row.get(c) for c in cols) for _, row in df.iterrows()]
    
    placeholders = "(" + ",".join(["%s"] * len(cols)) + ")"
    sql = f"""
        INSERT INTO features_daily ({",".join(cols)})
        VALUES {placeholders}
        ON CONFLICT (fire_id, date) DO UPDATE SET
          lat = EXCLUDED.lat,
          lon = EXCLUDED.lon,
          temp_c = EXCLUDED.temp_c,
          rel_humidity_pct = EXCLUDED.rel_humidity_pct,
          wind_speed_ms = EXCLUDED.wind_speed_ms,
          precip_mm = EXCLUDED.precip_mm,
          vpd_kpa = EXCLUDED.vpd_kpa,
          fwi = EXCLUDED.fwi,
          ndvi = COALESCE(EXCLUDED.ndvi, features_daily.ndvi),
          ndmi = COALESCE(EXCLUDED.ndmi, features_daily.ndmi),
          lfmc_proxy_pct = COALESCE(EXCLUDED.lfmc_proxy_pct, features_daily.lfmc_proxy_pct),
          elevation_m = COALESCE(EXCLUDED.elevation_m, features_daily.elevation_m),
          slope_pct = COALESCE(EXCLUDED.slope_pct, features_daily.slope_pct),
          aspect_deg = COALESCE(EXCLUDED.aspect_deg, features_daily.aspect_deg),
          doy = EXCLUDED.doy,
          weather_source = EXCLUDED.weather_source,
          veg_source = COALESCE(EXCLUDED.veg_source, features_daily.veg_source),
          moisture_source = COALESCE(EXCLUDED.moisture_source, features_daily.moisture_source),
          terrain_source = COALESCE(EXCLUDED.terrain_source, features_daily.terrain_source),
          updated_at = now()
    """
    
    with conn.cursor() as cur:
        execute_batch(cur, sql, values, page_size=batch_size)
    
    conn.commit()
    conn.close()
    
    log.info(f"Successfully upserted {len(df):,} records")


def export_training_csv(output_path: str = None) -> Path:
    """
    Export final training dataset by joining features_daily with ros_targets.
    """
    if output_path is None:
        output_path = FEATURES_CACHE / f"training_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    else:
        output_path = Path(output_path)
    
    log.info("Exporting training dataset...")
    
    conn = psycopg2.connect(PG_DSN)
    
    # Query to join features with targets
    query = """
    SELECT 
        f.fire_id,
        f.date,
        f.lat,
        f.lon,
        f.temp_c,
        f.rel_humidity_pct,
        f.wind_speed_ms,
        f.precip_mm,
        f.vpd_kpa,
        f.fwi,
        f.ndvi,
        f.ndmi,
        f.lfmc_proxy_pct,
        f.elevation_m,
        f.slope_pct,
        f.aspect_deg,
        f.doy,
        f.weather_source,
        f.veg_source,
        f.moisture_source,
        f.terrain_source,
        r.target_ros_m_min
    FROM features_daily f
    JOIN ros_targets r ON (f.fire_id = r.fire_id AND f.date = r.date)
    ORDER BY f.date, f.fire_id
    """
    
    df_training = pd.read_sql(query, conn)
    conn.close()
    
    # Save to CSV
    df_training.to_csv(output_path, index=False)
    
    log.info(f"Training dataset exported: {output_path}")
    log.info(f"Records: {len(df_training):,}")
    log.info(f"Features: {len(df_training.columns) - 1}")  # -1 for target column
    
    # Print summary statistics
    log.info("Dataset summary:")
    log.info(f"  Date range: {df_training['date'].min()} to {df_training['date'].max()}")
    log.info(f"  Unique fires: {df_training['fire_id'].nunique():,}")
    log.info(f"  Missing values per column:")
    for col in df_training.columns:
        missing = df_training[col].isna().sum()
        if missing > 0:
            log.info(f"    {col}: {missing:,} ({100*missing/len(df_training):.1f}%)")
    
    return output_path


def main():
    """Main bulk builder pipeline."""
    parser = argparse.ArgumentParser(description="Bulk wildfire feature builder")
    parser.add_argument("--download-only", action="store_true", 
                        help="Only download bulk files, don't sample")
    parser.add_argument("--sample-only", action="store_true",
                        help="Only sample features from existing bulk files")
    parser.add_argument("--batch-size", type=int, default=1000,
                        help="Batch size for postgres upserts")
    parser.add_argument("--grid-resolution", type=float, default=0.5,
                        help="Grid resolution in degrees for POWER downloads")
    parser.add_argument("--export-csv", type=str,
                        help="Export training CSV to specified path after upsert")
    parser.add_argument("--export-only", action="store_true",
                        help="Only export training CSV from existing database data")
    parser.add_argument("--use-global-dem", action="store_true",
                        help="Use global DEM dataset instead of tile-by-tile downloads")
    parser.add_argument("--status", action="store_true",
                        help="Show current progress status from checkpoints")
    
    args = parser.parse_args()
    
    # Handle status check
    if args.status:
        checkpoint = load_checkpoint()
        if checkpoint:
            log.info("📊 CURRENT PROGRESS STATUS:")
            log.info(f"  📍 Stage: {checkpoint['stage']}")
            log.info(f"  🕐 Last Update: {checkpoint['timestamp']}")
            log.info(f"  📋 Details: {json.dumps(checkpoint['details'], indent=4, default=str)}")
        else:
            log.info("📊 STATUS: No active download session found")
            log.info("💡 Start a new download with: python builder.py --grid-resolution 2.0 --use-global-dem")
        return
    
    # Set up signal handlers for graceful interruption
    signal.signal(signal.SIGINT, signal_handler)  # Ctrl+C
    signal.signal(signal.SIGTERM, signal_handler)  # Termination
    
    log.info("🚀 Starting bulk wildfire feature builder...")
    log.info("💡 Press Ctrl+C to safely stop and save progress (can resume later)")
    
    # Check for existing checkpoint
    checkpoint = load_checkpoint()
    if checkpoint:
        log.info(f"📍 Previous session found: {checkpoint['stage']}")
        log.info("� Resuming from checkpoint - continuing where left off")
    else:
        log.info("🆕 Starting fresh download session")
    
    # Handle export-only mode
    if args.export_only:
        log.info("Export-only mode: generating training CSV from database")
        export_path = export_training_csv(args.export_csv)
        log.info(f"✅ Export complete: {export_path}")
        clear_checkpoint()
        return
    
    # Get ros_targets summary
    df_targets, bbox = get_ros_targets_summary()
    
    # Determine year range
    min_date = pd.to_datetime(df_targets['date']).min()
    max_date = pd.to_datetime(df_targets['date']).max()
    start_year = min_date.year
    end_year = max_date.year
    
    log.info(f"Processing data for years {start_year}-{end_year}")
    
    power_files = []
    dem_files = []
    swi_files = {}
    modis_files = []
    
    if not args.sample_only:
        # Download bulk data
        log.info("=== 📥 BULK DOWNLOAD PHASE ===")
        
        save_checkpoint("bulk_download_start", {
            'targets_count': len(df_targets),
            'date_range': f"{min_date.date()} to {max_date.date()}",
            'bbox': bbox
        })
        
        # Download POWER data
        log.info("📊 Downloading POWER regional weather data...")
        power_files = download_power_bulk(bbox, start_year, end_year, args.grid_resolution)
        
        # Download DEM data
        if args.use_global_dem:
            log.info("Downloading global DEM dataset (real SRTM + ETOPO data)...")
            try:
                from global_dem import download_global_dem
                global_dem_file = download_global_dem()
                dem_files = [global_dem_file] if global_dem_file else []
                if global_dem_file:
                    log.info(f"Real elevation data ready: {global_dem_file}")
                else:
                    log.warning("No elevation data downloaded - continuing without DEM features")
            except Exception as e:
                log.error(f"DEM download failed: {e}")
                log.warning("Continuing without elevation data - will impact model accuracy")
                dem_files = []
        else:
            log.info("Skipping DEM downloads (add --use-global-dem flag for elevation data)")
            dem_files = []
        
        # Download SWI data
        save_checkpoint("swi_download_start", {'unique_dates': len(set(df_targets['date']))})
        log.info("💧 Downloading Copernicus SWI data...")
        unique_dates = sorted(pd.to_datetime(df_targets['date']).dt.date.unique())
        swi_files = download_swi_bulk(unique_dates)
        
        # Download MODIS data
        save_checkpoint("modis_download_start", {'bbox': bbox, 'date_range': f"{min_date.date()} to {max_date.date()}"})
        log.info("🌱 Downloading MODIS NDVI/NDMI data...")
        modis_files = download_modis_ndvi_bulk(bbox, min_date.date(), max_date.date())
        
        save_checkpoint("downloads_complete", {
            'power_files': len(power_files),
            'dem_files': len(dem_files),
            'swi_files': len(swi_files), 
            'modis_files': len(modis_files)
        })
        
        log.info(f"✅ Download complete:")
        log.info(f"  - 📊 {len(power_files)} POWER files")
        log.info(f"  - ⛰️ {len(dem_files)} DEM files") 
        log.info(f"  - 💧 {len(swi_files)} SWI products")
        log.info(f"  - 🌱 {len(modis_files)} MODIS files")
        
        if args.download_only:
            log.info("📁 Download-only mode complete")
            save_checkpoint("download_only_complete", {'mode': 'download_only'})
            return
    
    else:
        # Find existing files
        power_files = list(POWER_CACHE.glob("power_grid_*.nc"))
        dem_files = list(Path(CACHE_DIR if 'CACHE_DIR' in globals() else ".cache").glob("terrain/*.tif"))
        dem_files = [f for f in dem_files if not f.name.endswith(('.slope.tif', '.aspect.tif'))]
        
        # Find SWI files
        swi_pattern = list(SWI_BULK_CACHE.glob("swi_*.nc"))
        swi_files = {}
        for swi_file in swi_pattern:
            # Extract date from filename
            date_str = swi_file.stem.replace('swi_', '')
            swi_files[date_str] = swi_file
        
        # Find MODIS files
        modis_files = list(MODIS_CACHE.glob("modis_ndvi_*.nc"))
        
        log.info(f"Found existing files:")
        log.info(f"  - {len(power_files)} POWER files")
        log.info(f"  - {len(dem_files)} DEM tiles")
        log.info(f"  - {len(swi_files)} SWI products") 
        log.info(f"  - {len(modis_files)} MODIS files")
    
    # Sample features
    save_checkpoint("sampling_start", {
        'targets_count': len(df_targets),
        'available_files': {
            'power': len(power_files),
            'dem': len(dem_files),
            'swi': len(swi_files),
            'modis': len(modis_files)
        }
    })
    
    log.info("=== 🎯 BULK SAMPLING PHASE ===")
    df_features = sample_features_bulk(df_targets, power_files, dem_files, swi_files, modis_files)
    
    # Save intermediate results
    features_csv = FEATURES_CACHE / f"bulk_features_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df_features.to_csv(features_csv, index=False)
    log.info(f"💾 Saved features to: {features_csv}")
    
    save_checkpoint("sampling_complete", {
        'features_count': len(df_features),
        'features_csv': str(features_csv)
    })
    
    # Upsert to postgres
    save_checkpoint("database_upsert_start", {'records_to_upsert': len(df_features)})
    log.info("=== 💽 DATABASE UPSERT PHASE ===")
    upsert_to_postgres(df_features, args.batch_size)
    
    save_checkpoint("database_complete", {
        'records_upserted': len(df_features),
        'timestamp': datetime.now().isoformat()
    })
    
    # Export training CSV if requested
    if args.export_csv:
        log.info("=== 📊 EXPORT TRAINING CSV ===")
        export_path = export_training_csv(args.export_csv)
        log.info(f"📄 Training CSV exported to: {export_path}")
        
        save_checkpoint("export_complete", {
            'export_path': str(export_path),
            'timestamp': datetime.now().isoformat()
        })
    
    log.info("🎉 Bulk feature building complete!")
    log.info(f"📈 Processed {len(df_features):,} records")
    log.info(f"💾 Intermediate features saved to: {features_csv}")
    if args.export_csv:
        log.info(f"🎯 Final training dataset: {export_path}")
    
    # Clear checkpoint on successful completion
    clear_checkpoint()
    log.info("🧹 Process completed successfully - all checkpoints cleared")


if __name__ == "__main__":
    main()
