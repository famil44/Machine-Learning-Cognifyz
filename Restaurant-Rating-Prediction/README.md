# Restaurant Rating Prediction

Predicting a restaurant's aggregate rating from its other features, using the Zomato restaurant dataset.
Built as part of my **Cognifyz Technologies** Machine Learning internship (Level 1, Task: Predict Restaurant Ratings).

## Objective
Build a regression model that predicts `Aggregate rating` and find which features influence it most.

## Dataset
- Zomato restaurant data: about 9,500 restaurants, 21 columns
- Includes location, cuisines, cost, price range, votes, booking/delivery options and rating

## Approach
1. **Cleaning**
   - Removed "Not rated" restaurants (rating 0 and 0 votes). Keeping them inflates R², because the model just learns "0 votes = 0 rating".
   - Dropped identifiers and text columns (ID, name, address, locality verbose, currency, switch to order menu).
   - Dropped `Rating color` and `Rating text` to avoid **data leakage**, since they are derived from the target.
   - Dropped the 9 rows with missing cuisines.
2. **Feature engineering**
   - Cuisine count, main cuisine (top 15, others grouped), and 0/1 columns for the 20 most common cuisines
   - Label-encoded City and Locality
   - Yes/No columns mapped to 1/0
3. **Modelling**: 80/20 train/test split, compared 6 regression models
4. **Tuning**: RandomizedSearchCV on HistGradientBoostingRegressor
5. **Validation**: 5-fold cross-validation with shuffling (the data is ordered by country, so folds must be shuffled)
6. **Interpretation**: feature importance from Random Forest

## Results

| Model | R² | MAE |
|---|---|---|
| Linear Regression | 0.36 | 0.34 |
| Decision Tree | 0.37 | 0.32 |
| Gradient Boosting | 0.59 | 0.26 |
| Extra Trees | 0.61 | 0.25 |
| Random Forest | 0.61 | 0.25 |
| HistGradientBoosting | 0.62 | 0.25 |
| **HistGradientBoosting (tuned)** | **0.634** | **0.24** |

**5-fold cross-validated R²: 0.646 (±0.011)**

## Most influential features (Random Forest)

| Feature | Importance |
|---|---|
| Votes | 52.6% |
| Longitude | 10.4% |
| Latitude | 8.9% |
| Country Code | 4.6% |
| Locality | 4.5% |
| Average Cost for two | 4.4% |

## Key findings
- Tree-based ensembles clearly beat linear models, so the relationship between features and rating is non-linear.
- **Votes** is the strongest signal. Popular, established restaurants tend to have more reliable ratings.
- **Location** (longitude and latitude) comes second.
- **Cuisine type** has little effect compared with popularity and location.

## Limitations
- About 35% of the variation is unexplained. Food quality, service and review text are not in the dataset.
- `Votes` is not available for a brand-new restaurant, so the model works best on restaurants that already have reviews.
- Label encoding of City and Locality is simple. The same locality name can exist in different cities.
- Performance drops on unseen countries, because the data is grouped by country.

## Tech stack
Python, pandas, NumPy, scikit-learn, matplotlib

## How to run
1. Clone the repo and place `Dataset .csv` in the project folder (update the path in the notebook if needed).
2. Install requirements: `pip install pandas numpy scikit-learn matplotlib`
3. Open `Restaurant_Rating_Prediction.ipynb` and run all cells.

## Author
**Famil** | www.linkedin.com/in/familazeez | https://github.com/famil44
