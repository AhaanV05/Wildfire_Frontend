#!/usr/bin/env python3
"""
Bulk Builder Diagnostic Script
Gathers system and data metrics to predict processing times accurately.
"""

import os
import sys
import time
import psutil
import platform
import subprocess
import pandas as pd
import psycopg2
import requests
from pathlib import Path
from datetime import date, datetime
import json

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent / "Dataset_Builder"))
from config import PG_DSN, OPENTOPO_API_KEY, CDSE_USERNAME, CDSE_PASSWORD

def test_internet_speed():
    """Test internet connection speed"""
    print("🌐 Testing Internet Speed...")
    try:
        # Test download speed with a small file
        start_time = time.time()
        response = requests.get("https://httpbin.org/bytes/1048576", timeout=30)  # 1MB test
        end_time = time.time()
        
        if response.status_code == 200:
            download_time = end_time - start_time
            speed_mbps = (1 * 8) / download_time  # Convert to Mbps
            return {
                "status": "success",
                "speed_mbps": round(speed_mbps, 2),
                "latency_ms": round(download_time * 1000, 0)
            }
    except Exception as e:
        return {"status": "failed", "error": str(e)}
    
    return {"status": "unknown"}

def get_system_specs():
    """Get system specifications"""
    print("💻 Checking System Specifications...")
    
    try:
        # RAM
        ram = psutil.virtual_memory()
        ram_gb = round(ram.total / (1024**3), 1)
        ram_available_gb = round(ram.available / (1024**3), 1)
        ram_usage_pct = ram.percent
        
        # CPU
        cpu_count = psutil.cpu_count()
        cpu_usage = psutil.cpu_percent(interval=1)
        
        # Disk
        disk = psutil.disk_usage('C:' if platform.system() == 'Windows' else '/')
        disk_free_gb = round(disk.free / (1024**3), 1)
        
        return {
            "ram_total_gb": ram_gb,
            "ram_available_gb": ram_available_gb, 
            "ram_usage_pct": ram_usage_pct,
            "cpu_cores": cpu_count,
            "cpu_usage_pct": cpu_usage,
            "disk_free_gb": disk_free_gb,
            "platform": platform.system(),
            "python_version": platform.python_version()
        }
    except Exception as e:
        return {"error": str(e)}

def analyze_geographic_coverage():
    """Analyze geographic spread of ros_targets data"""
    print("🗺️  Analyzing Geographic Coverage...")
    
    try:
        conn = psycopg2.connect(PG_DSN)
        
        # Get geographic bounds and distribution
        query = """
        SELECT 
            MIN(lat) as min_lat, MAX(lat) as max_lat,
            MIN(lon) as min_lon, MAX(lon) as max_lon,
            COUNT(*) as total_records,
            COUNT(DISTINCT fire_id) as unique_fires,
            COUNT(DISTINCT date) as unique_dates,
            MIN(date) as start_date, MAX(date) as end_date
        FROM ros_targets
        """
        
        result = pd.read_sql(query, conn)
        row = result.iloc[0]
        
        # Calculate area coverage
        lat_range = row['max_lat'] - row['min_lat']
        lon_range = row['max_lon'] - row['min_lon']
        area_sq_degrees = lat_range * lon_range
        
        # Estimate grid points needed (for different resolutions)
        grid_0_5 = ((lat_range / 0.5) + 1) * ((lon_range / 0.5) + 1)
        grid_1_0 = ((lat_range / 1.0) + 1) * ((lon_range / 1.0) + 1)
        grid_2_0 = ((lat_range / 2.0) + 1) * ((lon_range / 2.0) + 1)
        
        # Estimate DEM tiles needed (0.1° tiles)
        dem_tiles = ((lat_range / 0.1) + 1) * ((lon_range / 0.1) + 1)
        
        conn.close()
        
        return {
            "lat_range": round(lat_range, 3),
            "lon_range": round(lon_range, 3),
            "area_sq_degrees": round(area_sq_degrees, 1),
            "total_records": int(row['total_records']),
            "unique_fires": int(row['unique_fires']),
            "unique_dates": int(row['unique_dates']),
            "date_range_days": (pd.to_datetime(row['end_date']) - pd.to_datetime(row['start_date'])).days + 1,
            "start_date": str(row['start_date']),
            "end_date": str(row['end_date']),
            "estimated_power_points": {
                "0.5_degree": int(grid_0_5),
                "1.0_degree": int(grid_1_0), 
                "2.0_degree": int(grid_2_0)
            },
            "estimated_dem_tiles": int(dem_tiles)
        }
        
    except Exception as e:
        return {"error": str(e)}

def test_api_response_times():
    """Test response times for each API endpoint"""
    print("⚡ Testing API Response Times...")
    
    results = {}
    
    # Test NASA POWER API
    try:
        print("  Testing NASA POWER...")
        start_time = time.time()
        url = "https://power.larc.nasa.gov/api/temporal/daily/point"
        params = {
            "parameters": "T2M",
            "community": "AG", 
            "latitude": "45.0",
            "longitude": "-120.0",
            "start": "20241001",
            "end": "20241001",
            "format": "JSON"
        }
        response = requests.get(url, params=params, timeout=30)
        end_time = time.time()
        
        results["nasa_power"] = {
            "status": "success" if response.status_code == 200 else f"error_{response.status_code}",
            "response_time_ms": round((end_time - start_time) * 1000, 0),
            "data_size_bytes": len(response.content) if response.status_code == 200 else 0
        }
    except Exception as e:
        results["nasa_power"] = {"status": "failed", "error": str(e)}
    
    # Test OpenTopography API
    try:
        print("  Testing OpenTopography...")
        start_time = time.time()
        url = "https://portal.opentopography.org/API/globaldem"
        params = {
            "demtype": "AW3D30",
            "south": 45.0,
            "north": 45.1,
            "west": -120.1,
            "east": -120.0,
            "outputFormat": "GTiff",
            "API_Key": OPENTOPO_API_KEY
        }
        response = requests.get(url, params=params, timeout=60)
        end_time = time.time()
        
        results["opentopo"] = {
            "status": "success" if response.status_code == 200 else f"error_{response.status_code}",
            "response_time_ms": round((end_time - start_time) * 1000, 0),
            "data_size_bytes": len(response.content) if response.status_code == 200 else 0
        }
    except Exception as e:
        results["opentopo"] = {"status": "failed", "error": str(e)}
    
    # Test Copernicus Data Space Ecosystem
    try:
        print("  Testing Copernicus CDSE...")
        if CDSE_USERNAME and CDSE_PASSWORD:
            start_time = time.time()
            token_url = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
            data = {
                "grant_type": "password",
                "client_id": "cdse-public",
                "username": CDSE_USERNAME,
                "password": CDSE_PASSWORD
            }
            response = requests.post(token_url, data=data, timeout=30)
            end_time = time.time()
            
            results["cdse"] = {
                "status": "success" if response.status_code == 200 else f"error_{response.status_code}",
                "response_time_ms": round((end_time - start_time) * 1000, 0)
            }
        else:
            results["cdse"] = {"status": "no_credentials"}
    except Exception as e:
        results["cdse"] = {"status": "failed", "error": str(e)}
    
    return results

def check_existing_cache():
    """Check what data is already cached"""
    print("📁 Checking Existing Cache Files...")
    
    cache_base = Path(".cache/bulk_data")
    cache_info = {}
    
    # Check each cache directory
    for cache_type in ["power", "dem", "swi", "modis", "features"]:
        cache_dir = cache_base / cache_type
        if cache_dir.exists():
            files = list(cache_dir.glob("*"))
            total_size = sum(f.stat().st_size for f in files if f.is_file())
            cache_info[cache_type] = {
                "file_count": len([f for f in files if f.is_file()]),
                "total_size_mb": round(total_size / (1024*1024), 1),
                "files": [f.name for f in files if f.is_file()][:5]  # First 5 files
            }
        else:
            cache_info[cache_type] = {"file_count": 0, "total_size_mb": 0}
    
    return cache_info

def calculate_time_predictions(geographic_data, system_data, api_data, internet_data):
    """Calculate predicted processing times based on collected data"""
    print("🔮 Calculating Time Predictions...")
    
    predictions = {}
    
    # POWER API predictions
    if geographic_data.get("estimated_power_points") and api_data.get("nasa_power", {}).get("response_time_ms"):
        power_response_time = api_data["nasa_power"]["response_time_ms"] / 1000  # Convert to seconds
        
        for resolution, points in geographic_data["estimated_power_points"].items():
            # Add 0.1s politeness delay per request
            total_time_sec = points * (power_response_time + 0.1)
            predictions[f"power_{resolution}"] = {
                "points": points,
                "estimated_hours": round(total_time_sec / 3600, 2),
                "estimated_minutes": round(total_time_sec / 60, 1)
            }
    
    # DEM predictions
    if geographic_data.get("estimated_dem_tiles") and api_data.get("opentopo", {}).get("response_time_ms"):
        dem_response_time = api_data["opentopo"]["response_time_ms"] / 1000
        dem_tiles = geographic_data["estimated_dem_tiles"]
        
        # DEM files are larger, estimate based on file size and internet speed
        if internet_data.get("speed_mbps"):
            # Assume ~5MB per DEM tile
            download_time_per_tile = (5 * 8) / internet_data["speed_mbps"]  # Convert MB to Mb, divide by Mbps
            total_dem_time = dem_tiles * (dem_response_time + download_time_per_tile)
        else:
            total_dem_time = dem_tiles * (dem_response_time + 5)  # Conservative estimate
            
        predictions["dem"] = {
            "tiles": dem_tiles,
            "estimated_hours": round(total_dem_time / 3600, 2),
            "estimated_minutes": round(total_dem_time / 60, 1)
        }
    
    # SWI predictions
    if geographic_data.get("unique_dates"):
        swi_files = geographic_data["unique_dates"]
        # Assume 2 minutes per SWI file (search + download)
        swi_time = swi_files * 120
        
        predictions["swi"] = {
            "files": swi_files,
            "estimated_hours": round(swi_time / 3600, 2),
            "estimated_minutes": round(swi_time / 60, 1)
        }
    
    # Feature sampling predictions
    if geographic_data.get("total_records") and system_data.get("ram_total_gb"):
        records = geographic_data["total_records"]
        
        # Estimate based on RAM and record count
        if system_data["ram_total_gb"] >= 16:
            sampling_rate = 1000  # records per second
        elif system_data["ram_total_gb"] >= 8:
            sampling_rate = 500
        else:
            sampling_rate = 200
            
        sampling_time = records / sampling_rate
        
        predictions["sampling"] = {
            "records": records,
            "estimated_minutes": round(sampling_time / 60, 1)
        }
    
    return predictions

def generate_report():
    """Generate comprehensive diagnostic report"""
    print("🚀 AgniRakshak Bulk Builder Diagnostic Report")
    print("=" * 60)
    
    report = {
        "timestamp": datetime.now().isoformat(),
        "internet": test_internet_speed(),
        "system": get_system_specs(),
        "geographic": analyze_geographic_coverage(), 
        "api_tests": test_api_response_times(),
        "cache": check_existing_cache()
    }
    
    # Calculate predictions
    report["predictions"] = calculate_time_predictions(
        report["geographic"], 
        report["system"],
        report["api_tests"],
        report["internet"]
    )
    
    # Print summary
    print("\n📊 SUMMARY:")
    print(f"Records to process: {report['geographic'].get('total_records', 'N/A'):,}")
    print(f"Date range: {report['geographic'].get('date_range_days', 'N/A')} days")
    print(f"Geographic area: {report['geographic'].get('area_sq_degrees', 'N/A')} sq degrees")
    print(f"System RAM: {report['system'].get('ram_total_gb', 'N/A')} GB")
    print(f"Internet speed: {report['internet'].get('speed_mbps', 'N/A')} Mbps")
    
    print("\n⏱️  ESTIMATED PROCESSING TIMES:")
    predictions = report.get("predictions", {})
    
    for key, pred in predictions.items():
        if "hours" in pred:
            print(f"  {key}: {pred['estimated_hours']} hours ({pred['estimated_minutes']} min)")
        else:
            print(f"  {key}: {pred['estimated_minutes']} minutes")
    
    # Save detailed report
    report_file = Path("diagnostic_report.json")
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"\n💾 Detailed report saved to: {report_file}")
    print(f"\n🎯 RECOMMENDATION:")
    
    if predictions.get("power_2.0_degree", {}).get("estimated_hours", 999) < 6:
        print("   ✅ 2.0° grid resolution recommended (~3-6 hours)")
    elif predictions.get("power_1.0_degree", {}).get("estimated_hours", 999) < 12:
        print("   ⚠️  1.0° grid resolution recommended (~6-12 hours)")
    else:
        print("   🐌 Consider processing smaller regions or overnight runs")
    
    return report

if __name__ == "__main__":
    try:
        report = generate_report()
    except Exception as e:
        print(f"❌ Error generating report: {e}")
        import traceback
        traceback.print_exc()