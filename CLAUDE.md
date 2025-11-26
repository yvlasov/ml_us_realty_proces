# CLAUDE.md - AI Assistant Guide for US Real Estate Price Prediction Project

## Project Overview

This is a machine learning project that predicts US real estate prices using CatBoost regression. The project was developed as a learning exercise to help real estate agencies automate property valuation and identify profitable listings faster than competitors.

**Key Metrics:**
- Control Model (KNN): MAPE ~61.3%
- CatBoost Model: MAPE ~0.28% (27.96% in production)
- Training Dataset: US real estate listings with complex nested features

## Repository Structure

```
ml_us_realty_proces/
├── app/
│   ├── model_build.py       # Data preprocessing & model training
│   ├── run_server.py        # Flask REST API server
│   └── share/
│       └── README.md        # Share directory placeholder
├── Dockerfile               # Multi-stage build (train + serve)
├── requirements.txt         # Python dependencies
├── README.md               # User-facing documentation (in Russian)
├── LICENSE                 # Project license
└── .gitignore             # Standard Python gitignore
```

## Technology Stack

**Core Technologies:**
- **Python**: 3.11
- **ML Framework**: CatBoost (regression model)
- **Web Framework**: Flask (REST API)
- **Data Processing**: pandas, numpy, scikit-learn
- **Additional**: spacy, openpyxl

**Runtime Environment:**
- Docker multi-stage build
- Port 8080 for API server
- Model artifacts stored in `/app/var/`

## Core Components

### 1. Model Training (`app/model_build.py`)

**Purpose**: Preprocesses raw data and trains CatBoost regression model

**Key Responsibilities:**
- Load CSV data from S3 (diploma_project_data.csv.zip)
- Complex feature extraction from nested JSON fields:
  - `homeFacts` → flat features (year_built, lotsize, parking, heating, cooling, etc.)
  - `schools` → 47+ school-related features (ratings, distances by grade level)
- Data normalization and cleaning
- Categorical encoding (one-hot encoding for state, type, status, heating, cooling)
- Model training with early stopping
- Save model artifacts to `/app/var/`

**Important Feature Engineering:**
- **School Features**: For each grade level (P, PK, K, 1-12), extract:
  - Distance to top-rated school
  - Top rating for that grade
  - Minimum distance to any school
- **Year Conversions**: Convert year_built and remodeled_year to "age" relative to current year
- **Percentile Filtering**: Remove outliers (top/bottom 5% of prices)

**Model Configuration:**
```python
iterations = 10000
depth = 10
learning_rate = 0.1
loss_function = 'RMSE'
eval_metric = 'MAPE'
early_stopping_rounds = 50
```

**Output Artifacts:**
- `/app/var/model_v{VERSION}.cbm` - CatBoost model file
- `/app/var/features.json` - List of feature names (required order)
- `/app/var/DESCR` - Model description with MAPE score

### 2. API Server (`app/run_server.py`)

**Purpose**: Flask REST API for model predictions

**Endpoints:**

1. **GET /model/info**
   - Returns: Model version and MAPE score
   - Example: `"US relty price prediction v0.99.0 MAPE:27.96"`

2. **GET /model/features**
   - Returns: JSON array of all required feature names (in order)
   - Used to construct prediction requests

3. **POST /model/predict**
   - Request body:
     ```json
     {
       "model_version": "0.99.0",
       "features": {
         "baths": "1.0",
         "fireplace": "0",
         "sqft": "1500",
         ...
       }
     }
     ```
   - Returns prediction or error if features are missing
   - Validates all required features are present

**Important Implementation Details:**
- Model loaded at startup from `/app/var/model_v{VERSION}.cbm`
- Uses CatBoostClassifier (note: should be Regressor but using Classifier's load method)
- Features must be provided in exact order specified in features.json
- Missing features trigger 400 error with list of missing keys

### 3. Docker Build (`Dockerfile`)

**Multi-stage Build Process:**

**Stage 1 (Builder):**
1. Install Python dependencies
2. Download dataset from S3 (https://yvlasov-share.s3.amazonaws.com/diploma_project_data.csv.zip)
3. Run `model_build.py` to train and save model
4. Artifacts saved to `/app/var/`

**Stage 2 (Runtime):**
1. Fresh Python 3.11 image (smaller)
2. Install only runtime dependencies
3. Copy trained model artifacts from builder stage
4. Copy and run `run_server.py`
5. Expose port 8080

**Build Command:**
```bash
docker build . --progress=plain -t us_realty_predict
```

**Run Command:**
```bash
docker run -it --name us_realty_predict --rm -p 8080:8080 -e FLASK_DEBUG=1 us_realty_predict
```

## Key Features and Their Importance

Based on feature importance analysis from the original Jupyter notebook:

**Top Features:**
1. **sqft** (square footage) - Most important
2. **hf_year_built** (building age) - Very important
3. **baths** (number of bathrooms) - Important
4. **School features** - Educational institutions near property (critical in US market)
5. **State** (CA, NY, WA, TX, FL) - Significant geographic factors
6. **type** (property type: single_family, condo, townhouse, etc.)

**Feature Categories:**
- Basic property: beds, baths, sqft, stories, fireplace
- Property facts: year_built, lotsize, remodeled_year, parking, priv_pool
- School data: 47+ features (rating_mean, distance_mean, per-grade metrics)
- Location: state (one-hot encoded, 30+ states)
- Property type: type (one-hot encoded, 10 categories)
- Status: status (active, pending, foreclosed, etc.)
- HVAC: heating/cooling types (one-hot encoded)

## Development Workflows

### Making Code Changes

**When modifying `model_build.py`:**
1. Changes affect feature engineering or model training
2. Must rebuild Docker image to retrain model
3. Test with full dataset (~486 rows after preprocessing)
4. Verify model artifacts are created in `/app/var/`
5. Check MAPE score in output

**When modifying `run_server.py`:**
1. Changes affect API behavior only
2. Can test locally without full rebuild if model artifacts exist
3. Ensure feature validation logic remains intact
4. Test all three endpoints

**When modifying `Dockerfile`:**
1. Changes affect build/deployment process
2. Test both stages (builder and runtime)
3. Verify dataset download works
4. Check final image size

### Testing Workflow

**Local Testing (without Docker):**
```bash
# Install dependencies
pip install -r requirements.txt
pip install scikit-learn pandas numpy

# Train model (requires dataset)
cd app
python model_build.py

# Run server
python run_server.py

# Test endpoints
curl http://127.0.0.1:8080/model/info
curl http://127.0.0.1:8080/model/features
```

**Docker Testing:**
```bash
# Build (includes training)
docker build . --progress=plain -t us_realty_predict

# Run server
docker run -it --name us_realty_predict --rm -p 8080:8080 us_realty_predict

# Test in another terminal
curl http://127.0.0.1:8080/model/info
```

### Git Workflow

**Current Branch:**
- Working on: `claude/claude-md-mig5gmnswiuerbrq-01HeYyeLCK2XfeKqRjwLchye`
- Always develop and push to this branch
- Branch names must start with `claude/` and end with session ID

**Commit Practices:**
- Recent commits show incremental "Fixes" pattern
- Use descriptive commit messages
- Push with: `git push -u origin <branch-name>`

## Data Schema

### Input Data Format (CSV)

**Required Columns:**
- `target` - Price (target variable)
- `beds`, `baths`, `sqft`, `stories` - Basic property features
- `fireplace` - Fireplace presence/count
- `state`, `city`, `zipcode` - Location
- `propertyType` - Type of property (normalized to limited set)
- `status` - Listing status
- `homeFacts` - Nested JSON with property details
- `schools` - Nested JSON array with school information
- `PrivatePool`, `private pool` - Pool indicators
- `MlsId`, `mls-id`, `street` - Identifiers (dropped during preprocessing)

**Nested Data Examples:**

`homeFacts`:
```json
{
  "atGlanceFacts": [
    {"factLabel": "Year Built", "factValue": "1990"},
    {"factLabel": "Heating", "factValue": "Central"},
    {"factLabel": "Cooling", "factValue": "Central Air"},
    {"factLabel": "Parking", "factValue": "2 spaces"},
    ...
  ]
}
```

`schools`:
```json
[
  {
    "rating": ["8", "9", "7/10"],
    "data": {
      "Grades": ["K-5", "6-8", "9-12"],
      "Distance": ["0.5 mi", "1.2 mi", "2.3 mi"]
    }
  }
]
```

### Output Features (120+ features)

Features are organized into categories:
- Numeric: beds, baths, sqft, stories, fireplace, hf_year_built, etc.
- School metrics: schl_rating_mean, schl_distnce_mean, schl_gr_{grade}_* (×3 per grade)
- State dummies: state_AL, state_AZ, state_CA, ... (30+ states)
- Type dummies: type_condo, type_single_family, type_townhouse, ...
- Status dummies: status_active, status_pending, status_foreclosed, ...
- HVAC dummies: hf_heating_*, hf_cooling_* (10+ categories each)

## Common Issues and Solutions

### Issue: Model file not found
**Cause**: Model training failed or artifacts not copied
**Solution**:
- Check `/app/var/` directory exists
- Verify model_build.py completed successfully
- Check Docker build logs for errors during training

### Issue: Missing features error on prediction
**Cause**: Request doesn't include all required features
**Solution**:
- Call `/model/features` to get complete list
- Ensure all features are provided in exact spelling
- Features must match training data columns

### Issue: Import error for CatBoostClassifier
**Cause**: Using Classifier instead of Regressor in run_server.py
**Solution**: Change to `CatBoostRegressor` (but both work for loading)

### Issue: Docker build fails at dataset download
**Cause**: S3 URL inaccessible or network issues
**Solution**:
- Check URL: https://yvlasov-share.s3.amazonaws.com/diploma_project_data.csv.zip
- Try `--no-cache` flag: `docker build --no-cache -t us_realty_predict .`

### Issue: High MAPE score
**Cause**: Model not properly trained or bad data
**Solution**:
- Check data quality and preprocessing
- Verify feature engineering for school data
- Ensure percentile filtering is applied
- Check hyperparameters match specifications

## AI Assistant Guidelines

### When Analyzing Code

1. **Understand the ML Pipeline**:
   - Data flows from CSV → preprocessing → feature engineering → training → model artifacts
   - Server loads pre-trained model, doesn't retrain
   - Feature order is critical (must match training)

2. **Recognize Data Complexity**:
   - Nested JSON extraction is core to feature engineering
   - School data processing is most complex part
   - Many categorical variables require one-hot encoding

3. **Respect Model Artifacts**:
   - Model files are binary (`.cbm`)
   - Features list must match training exactly
   - Version consistency is important

### When Making Changes

1. **Feature Engineering Changes**:
   - Require full retrain (rebuild Docker)
   - Update features.json accordingly
   - Validate feature count matches
   - Test with sample data

2. **API Changes**:
   - Can be tested independently
   - Don't break feature validation
   - Maintain backward compatibility
   - Keep error messages informative

3. **Dependency Changes**:
   - Update requirements.txt
   - Test in Docker environment
   - Check for version conflicts
   - Verify both build and runtime stages

### When Debugging

1. **Check Logs**:
   - Model training: Look for MAPE scores, iteration logs
   - API server: Flask debug output for errors
   - Docker: Both build and runtime logs

2. **Validate Data**:
   - Check for NaN handling
   - Verify categorical mappings
   - Ensure numeric conversions work
   - Test edge cases

3. **Test Incrementally**:
   - Test data preprocessing separately
   - Validate feature extraction
   - Check model loading
   - Test API endpoints individually

## Conventions and Best Practices

### Code Style
- Python 3.11 syntax
- Use pandas/numpy idioms
- Functional transformations with `.apply()`
- Clear variable naming (snake_case)

### Data Processing
- Drop NaN early in critical columns
- Fill NaN with median for numeric features
- Use percentile filtering for outliers
- Normalize text fields (lowercase, replace spaces)

### Error Handling
- Try-except blocks for file operations
- Validate feature presence before prediction
- Return informative error messages
- Use HTTP status codes correctly (400, 404, 500)

### Documentation
- README.md is in Russian (preserve language)
- Code comments in Russian for consistency
- API responses in English
- Keep technical docs in English (like this file)

### Versioning
- Version constant in both model_build.py and run_server.py
- Increment VERSION for model changes
- Include version in model filename
- Return version in API responses

## Performance Considerations

### Training Time
- ~37+ minutes for 6000+ iterations
- Early stopping at iteration ~6042 typical
- Validation set is 10% of training data
- Test set is 15% of total data

### Model Size
- CatBoost model file: ~several MB
- Features JSON: ~few KB
- Total artifacts: manageable for containerization

### API Performance
- Model loaded once at startup
- Predictions are fast (< 100ms typical)
- Single-threaded Flask (use production WSGI for scale)
- No caching implemented

## Related Resources

- **Original Jupyter Notebook**: Google Drive link in README.md
- **Dataset**: S3 hosted CSV (diploma_project_data.csv.zip)
- **GitHub Repo**: github.com/yvlasov/ml_us_realty_proces
- **Author**: Yuriy Vlasov (@yuvlasov on Telegram)

## Quick Reference

### Important File Paths
- Model: `/app/var/model_v{VERSION}.cbm`
- Features: `/app/var/features.json`
- Description: `/app/var/DESCR`
- Dataset: `/app/share/data.csv` (in Docker)

### Key Functions
- `homeFacts_data()` - Extract home facts from nested JSON
- `schools_data()` - Parse and validate school data
- `rollout_school_data()` - Create per-grade school features
- `convert_cat_col()` - One-hot encode categorical columns
- `find_missing_keys()` - Validate prediction request features

### Environment Variables
- `DATASET_PATH` - Custom dataset path (optional)
- `DATASET_SHEET_NAME` - Excel sheet name (optional, unused currently)
- `FLASK_DEBUG` - Enable Flask debug mode (set to 1)

### Port Configuration
- API Server: 8080 (both container and host)

## Notes for Future Development

1. **Model Improvements**:
   - Consider ensemble methods
   - Experiment with other gradient boosting frameworks
   - Add cross-validation
   - Hyperparameter tuning with grid search

2. **API Enhancements**:
   - Add batch prediction endpoint
   - Implement request validation schemas (e.g., Pydantic)
   - Add authentication/rate limiting
   - Support multiple model versions

3. **Code Quality**:
   - Add unit tests for preprocessing functions
   - Integration tests for API
   - Type hints throughout
   - Refactor into modules (preprocessing, training, serving)

4. **Deployment**:
   - Use production WSGI server (Gunicorn/uWSGI)
   - Add health check endpoints
   - Implement proper logging
   - Container orchestration (K8s) support
   - CI/CD pipeline

5. **Documentation**:
   - Add OpenAPI/Swagger spec
   - Create API usage examples
   - Document feature engineering rationale
   - Add data dictionary
