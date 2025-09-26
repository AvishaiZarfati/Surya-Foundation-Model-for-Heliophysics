import shutil
import tempfile

# Copy one file to a simple path and test
test_file = nc_files[0]
with tempfile.NamedTemporaryFile(suffix='.nc', delete=False) as tmp:
    shutil.copy2(test_file, tmp.name)
    
    # Try reading from the copied file
    with xr.open_dataset(tmp.name, engine='netcdf4') as ds:
        data = ds[var_name].values