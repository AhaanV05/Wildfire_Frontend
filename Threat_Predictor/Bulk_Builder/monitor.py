#!/usr/bin/env python3
"""
Memory and storage monitor for bulk builder
"""

import psutil
import time
from pathlib import Path

def monitor_resources():
    """Monitor RAM and disk usage during bulk building"""
    
    while True:
        # RAM usage
        memory = psutil.virtual_memory()
        ram_used_gb = (memory.total - memory.available) / (1024**3)
        ram_percent = memory.percent
        
        # Disk usage for cache
        cache_path = Path(".cache")
        if cache_path.exists():
            cache_size_mb = sum(f.stat().st_size for f in cache_path.rglob("*") if f.is_file()) / (1024**2)
        else:
            cache_size_mb = 0
            
        print(f"RAM: {ram_used_gb:.1f}GB ({ram_percent:.1f}%) | Cache: {cache_size_mb:.0f}MB")
        time.sleep(60)  # Update every minute

if __name__ == "__main__":
    monitor_resources()