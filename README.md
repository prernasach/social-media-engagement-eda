# Social Media Engagement EDA

## The Business Problem
What actually drives engagement on social media? Is it posting time, content type, caption length, or follower count? How can a brand optimise its social strategy using data?

## Dataset
This project uses simulated data reflecting real engagement patterns. To use real data:
- **Kaggle "Instagram Reach Analysis"** — instagram insights dataset
- **Meta Business Suite** — export your own page analytics as CSV
- **LinkedIn Analytics** — export post performance directly from the platform

Replace `generate_data()` with `pd.read_csv('your_file.csv')` to use your own data.

## Key Findings
1. **Video and carousel content** consistently outperform static images across all platforms
2. **Posting between 6–9pm** drives the highest engagement rates — morning posts underperform
3. **Follower count and engagement rate are inversely correlated** — larger accounts have lower ER, smaller accounts punch above their weight
4. **Optimal caption length** is 100–150 characters — too short or too long both hurt engagement

## Charts

### 1. Platform Comparison
![Platform Comparison](images/01_platform_comparison.png)

### 2. Engagement by Content Type
![Content Type](images/02_content_type.png)

### 3. Timing Analysis
![Timing Analysis](images/03_timing_analysis.png)

### 4. Followers vs Engagement Rate
![Followers vs ER](images/04_followers_vs_er.png)

### 5. Hashtag & Caption Analysis
![Hashtag Caption](images/05_hashtag_caption.png)

## How to Run
1. `pip install pandas numpy matplotlib seaborn scipy`
2. `python eda.py`
3. Charts saved to `/outputs/`

## Tools Used
Python · pandas · numpy · matplotlib · seaborn · scipy