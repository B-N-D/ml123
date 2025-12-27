# Data Input Folder

## Purpose
Place your CSV data files here for analysis.

## Required Files

The analysis requires **three CSV files** representing different structural states:

1. **`original.csv`** - Original/undamaged structure measurements
2. **`damaged.csv`** - Damaged structure measurements  
3. **`repaired.csv`** - Repaired structure measurements

## CSV File Format

Your CSV files should contain accelerometer data in the following format:

```
sensor1, sensor2, sensor3, sensor4, ...
0.0012, 0.0015, 0.0011, 0.0013, ...
0.0013, 0.0016, 0.0012, 0.0014, ...
...
```

### Requirements:

- **Format:** Comma-separated values (CSV)
- **Header:** Optional (can include sensor names or be pure numeric data)
- **Columns:** Each column represents one accelerometer sensor
- **Rows:** Each row represents one time sample
- **Data Type:** Numeric (floating point)
- **No missing values:** All cells must contain valid numbers

### Recommendations:

- **Sampling Rate:** 1000 Hz (configurable in config.py)
- **Duration:** At least 3 seconds (3000+ samples at 1000 Hz)
- **Number of Sensors:** At least 4-8 sensors recommended
- **Same structure:** All three files must have:
  - Same number of columns (sensors)
  - Same sampling rate
  - Similar duration (can vary slightly)

## Example Data Structure

```
Time,Sensor_1,Sensor_2,Sensor_3,Sensor_4
0.000,0.0012,0.0015,0.0011,0.0013
0.001,0.0013,0.0016,0.0012,0.0014
0.002,0.0011,0.0014,0.0010,0.0012
...
```

Or without headers:
```
0.0012,0.0015,0.0011,0.0013
0.0013,0.0016,0.0012,0.0014
0.0011,0.0014,0.0010,0.0012
...
```

## Quick Start

1. Place your three CSV files in this folder:
   ```bash
   data_input/
   ├── original.csv
   ├── damaged.csv
   └── repaired.csv
   ```

2. Run the complete analysis:
   ```bash
   ./run_complete_analysis.sh
   ```

That's it! The system will:
- Validate your data
- Extract features
- Train models
- Generate predictions
- Create a comprehensive report

## Data Validation

The system automatically validates your data for:
- ✓ File existence and readability
- ✓ Consistent dimensions across files
- ✓ Numeric data types
- ✓ No missing values
- ✓ Reasonable signal characteristics
- ✓ Sufficient duration
- ✓ Signal-to-noise ratio

Any issues will be reported before analysis begins.

## Troubleshooting

### "File not found" error
- Ensure files are named exactly: `original.csv`, `damaged.csv`, `repaired.csv`
- Check files are in the `data_input/` directory
- Verify file permissions (readable)

### "Shape mismatch" error
- All three files must have the same number of columns
- Check that you're using data from the same sensor setup

### "Invalid data" error
- Ensure all values are numeric
- Remove any text headers (or ensure they're in row 1 only)
- Check for missing values (NaN, empty cells)

### "Insufficient data" error
- Files should have at least 3000 rows (3 seconds at 1000 Hz)
- Increase recording duration

### "Poor signal quality" warning
- Check sensor calibration
- Verify proper sensor mounting
- Ensure adequate excitation of structure

## Sample Data

If you don't have data yet, the system will use sample data from:
```
../python123/sample_data/
```

## Data Privacy

Your data files remain local and are never transmitted. All processing is done on your machine.

## Need Help?

See `TROUBLESHOOTING.md` for common issues and solutions.
