import pandas as pd
import matplotlib.pyplot as plt 
# ============================================================
# 1. LOAD AND INSPECT THE ORIGINAL DATASET
# ============================================================

reddit = pd.read_csv('./combined_reddit.csv')

print("\nColumn names:")
print(reddit.columns.to_list())

print("\nDataset shape:")
print(reddit.shape)

print("\nDataset information:")
reddit.info()

print("\nMissing values:")
print(reddit.isnull().sum())

print("\nExact duplicate rows:")
print(reddit.duplicated().sum())

print("\nData types:")
print(reddit.dtypes)


# ============================================================
# 2. INVESTIGATE MISSING VALUES
# ============================================================

print("\nMissing flair values:")
print(reddit['flair'].isna().value_counts(dropna=False))

print("\nMissing flair by subreddit:")
print(reddit[reddit['flair'].isna()]['subreddit'].value_counts())

missing = pd.DataFrame({
    'missing_count': reddit.isnull().sum(),
    'missing_percentage': (reddit.isnull().mean() * 100).round(2)
})

missing = missing[missing['missing_count'] > 0]

print("\nMissing count and percentage:")
print(missing.sort_values(
    by='missing_percentage',
    ascending=False
))

# Examine missing-value combinations
print("\nBoth text and flair missing:",
      (reddit['text'].isna() & reddit['flair'].isna()).sum())

print("Only text missing:",
      (reddit['text'].isna() & reddit['flair'].notna()).sum())

print("Only flair missing:",
      (reddit['text'].notna() & reddit['flair'].isna()).sum())

print("Neither missing:",
      (reddit['text'].notna() & reddit['flair'].notna()).sum())


# ============================================================
# 3. STANDARDIZE BLANK VALUES AND CREATE ANALYSIS DATASET
# ============================================================

# Convert blank strings and whitespace-only values into missing values
for col in ['text', 'title']:
    reddit[col] = reddit[col].replace(r'^\s*$', pd.NA, regex=True)

for col in ['flair']:
    reddit[col] = reddit[col].replace(r'^\s*$', pd.NA, regex=True)

# Retain records with both text and flair available
reddit_train = reddit.dropna(
    subset=['text', 'flair']
).copy()

print("\nOriginal records:", len(reddit))
print("Filtered records:", len(reddit_train))
print("Excluded records:", len(reddit) - len(reddit_train))

print("\nFiltered dataset shape:")
print(reddit_train.shape)


# ============================================================
# 4. EXPLORE CATEGORICAL AND TEXT COLUMNS
# ============================================================

obj_cols = reddit_train.select_dtypes(include='object').columns

for col in obj_cols:
    print(f"\nColumn: {col}")
    print("Unique values:", reddit_train[col].nunique())
    print("Total records:", len(reddit_train))
    print("Sample values:")
    print(reddit_train[col].dropna().unique()[:5])

print("\nUnique titles:", reddit_train['title'].nunique())
print(reddit_train['title'].value_counts())

print("\nUnique authors:", reddit_train['author'].nunique())
print(reddit_train['author'].value_counts())

print("\nUnique flair values:", reddit_train['flair'].nunique())
print(reddit_train['flair'].value_counts())

print("\nUnique subreddits:", reddit_train['subreddit'].nunique())
print(reddit_train['subreddit'].value_counts())

print("\nUnique companies:", reddit_train['company'].nunique())
print(reddit_train['company'].value_counts())


# ============================================================
# 5. CONVERT DATA TYPES
# ============================================================

# Convert categorical columns to category data type
category_cols = ['flair', 'subreddit', 'company']

for col in category_cols:
    reddit_train[col] = reddit_train[col].astype('category')

# Convert date columns into datetime format
reddit_train['created_datetime'] = pd.to_datetime(
    reddit_train['created_datetime'],
    errors='coerce'
)

reddit_train['created_utc'] = pd.to_datetime(
    reddit_train['created_utc'],
    unit='s',
    utc=True,
    errors='coerce'
)

print("\nUpdated data types:")
print(reddit_train.dtypes)


# ============================================================
# 6. INVESTIGATE DUPLICATE POST IDS
# ============================================================

# Check exact duplicate records and repeated post identifiers
print("\nRepeated ID records:",
      reddit_train['id'].duplicated().sum())

print("Exact duplicate rows:",
      reddit_train.duplicated().sum())

print("\nEmpty titles:", reddit_train['title'].isna().sum())
print("Empty text:", reddit_train['text'].isna().sum())

# Retrieve all records associated with repeated post IDs
duplicate_ids = reddit_train[
    reddit_train['id'].duplicated(keep=False)
].copy()

print("\nRows with repeated IDs:", len(duplicate_ids))

print("\nSample repeated ID records:")
print(duplicate_ids.sort_values('id').head(20))

# Compare repeated records across companies and engagement metrics
duplicate_check = reddit_train.groupby('id').agg(
    records=('id', 'size'),
    company=('company', 'nunique'),
    titles=('title', 'nunique'),
    subreddits=('subreddit', 'nunique'),
    scores=('score', 'nunique'),
    comments=('num_comments', 'nunique'),
    ratios=('upvote_ratio', 'nunique')
)

print("\nDuplicate ID summary:")
print(duplicate_check.describe())

# Identify IDs associated with multiple companies
multiple_company_ids = duplicate_check[
    duplicate_check['company'] > 1
]

print("\nIDs associated with multiple companies:")
print(multiple_company_ids.head(20))

print("\nTotal records:", len(reddit_train))
print("Unique post IDs:", reddit_train['id'].nunique())
print("Extra records from repeated IDs:",
      len(reddit_train) - reddit_train['id'].nunique())

print("IDs associated with multiple companies:",
      len(multiple_company_ids))

# Identify repeated ID-company combinations
same_company_duplicates = reddit_train.groupby(
    ['id', 'company'],
    observed=True
).size()

same_company_duplicates = same_company_duplicates[
    same_company_duplicates > 1
]

print("\nRepeated ID-company combinations:",
      len(same_company_duplicates))

print(same_company_duplicates.head(20))

# Compare engagement metric variations among repeated IDs
print("\nConflicting engagement metrics:")

print("IDs with different scores:",
      (duplicate_check['scores'] > 1).sum())

print("IDs with different comment counts:",
      (duplicate_check['comments'] > 1).sum())

print("IDs with different upvote ratios:",
      (duplicate_check['ratios'] > 1).sum())

# Inspect a known repeated post ID
print("\nExample repeated post ID:")
print(
    reddit_train[reddit_train['id'] == '10dff5b'][
        ['id', 'company', 'score', 'num_comments',
         'upvote_ratio', 'created_datetime']
    ].to_string(index=False)
)

# Inspect an example with conflicting scores
conflicting_ids = duplicate_check[
    duplicate_check['scores'] > 1
].index

if len(conflicting_ids) > 0:
    sample_id = conflicting_ids[0]

    print("\nExample of conflicting engagement metrics:")
    print(
        reddit_train[reddit_train['id'] == sample_id][
            ['id', 'company', 'score', 'num_comments',
             'upvote_ratio', 'created_datetime']
        ].to_string(index=False)
    )


# ============================================================
# 7. VALIDATE DATA QUALITY
# ============================================================

# Check for invalid engagement values
print("\nNegative scores:",
      (reddit_train['score'] < 0).sum())

print("Negative comments:",
      (reddit_train['num_comments'] < 0).sum())

# Verify that upvote ratios fall within the expected range
invalid_ratio = (
    (reddit_train['upvote_ratio'] < 0) |
    (reddit_train['upvote_ratio'] > 1)
)

print("Invalid upvote ratios:", invalid_ratio.sum())

print("\nUpvote ratio summary:")
print(reddit_train['upvote_ratio'].describe())

print("\nSample upvote ratios:")
print(reddit_train['upvote_ratio'].unique()[:20])

# Validate date completeness and chronological consistency
print("\nMissing dates:",
      reddit_train['created_datetime'].isna().sum())

print("Future dates:",
      (reddit_train['created_datetime'] > pd.Timestamp.now()).sum())

# Verify categorical values
print("\nCompany distribution:")
print(reddit_train['company'].value_counts(dropna=False))

print("\nSubreddit distribution:")
print(reddit_train['subreddit'].value_counts(dropna=False))

print("\nRemaining missing values:")
print(reddit_train.isnull().sum())


# ============================================================
# 8. CALCULATE OVERALL KPIs
# ============================================================

kpis = {
    'Total Records': len(reddit_train),
    'Unique Posts': reddit_train['id'].nunique(),
    'Total Comments': reddit_train['num_comments'].sum(),
    'Average Score': reddit_train['score'].mean(),
    'Average Comments Per Record': reddit_train['num_comments'].mean(),
    'Average Upvote Ratio': reddit_train['upvote_ratio'].mean()
}

print("\nOverall KPI Analysis:")

for name, value in kpis.items():
    print(f"{name}: {value:.2f}")


# ============================================================
# 9. ANALYZE COMPANY PERFORMANCE
# ============================================================

company_performance = reddit_train.groupby(
    'company',
    observed=True
).agg(
    total_posts=('id', 'nunique'),
    total_comments=('num_comments', 'sum'),
    average_score=('score', 'mean'),
    average_comments=('num_comments', 'mean'),
    average_upvote_ratio=('upvote_ratio', 'mean')
).round(2)

print("\nCompany Performance Analysis:")
print(company_performance)


# ============================================================
# 10. ANALYZE SUBREDDIT PERFORMANCE
# ============================================================

subreddit_performance = reddit_train.groupby(
    'subreddit',
    observed=True
).agg(
    total_posts=('id', 'nunique'),
    total_comments=('num_comments', 'sum'),
    average_score=('score', 'mean'),
    average_comments=('num_comments', 'mean'),
    average_upvote_ratio=('upvote_ratio', 'mean')
).round(2)

print("\nSubreddit Performance Analysis:")
print(subreddit_performance.sort_values(
    by='total_posts',
    ascending=False
))


# ============================================================
# 11. ANALYZE COMPANY-WISE SUBREDDIT PERFORMANCE
# ============================================================

company_subreddit = reddit_train.groupby(
    ['company', 'subreddit'],
    observed=True
).agg(
    total_comments=('num_comments', 'sum'),
    total_posts=('id', 'nunique'),
    average_score=('score', 'mean'),
    average_comments=('num_comments', 'mean')
).round(2)

print("\nSubreddit Discussion by Company:")
print(company_subreddit)


# ============================================================
# 12. ANALYZE MONTHLY PERFORMANCE
# ============================================================

# Extract calendar month from the post creation date
reddit_train['month'] = reddit_train['created_datetime'].dt.to_period('M')

monthly_performance = reddit_train.groupby(
    ['month', 'company'],
    observed=True
).agg(
    total_posts=('id', 'nunique'),
    total_comments=('num_comments', 'sum'),
    average_score=('score', 'mean')
).round(2)

print("\nMonthly Company Performance:")
print(monthly_performance)



#===============================================================
#                  Analyze post engagement
#===============================================================

post_engagement = reddit_train.groupby('id',observed=True).agg(
    total_comments=('num_comments', 'mean'),
    company=('company', 'first')
).reset_index()


# overall post engagement
post_engagement['total_comments'].describe().round(2)

print("\n",post_engagement)


# compare company by engagement
company_engagement = post_engagement.groupby('company',observed=True).agg(
    total_posts=('id', 'count'),
    total_comments=('total_comments', 'sum'),
    average_comments=('total_comments', 'mean'),
    median_comments=('total_comments', 'median')   
).round(2)
print("\n",company_engagement)

# most discussed posts
print("\n",post_engagement.sort_values(
    'total_comments' , ascending=False
).head(20))

# 14. Analyze content patterns

# Content patterns by company and flair
content_pattern=(reddit_train.groupby(['company','flair'],observed=True)).size().reset_index(name='post_count')
content_pattern = content_pattern.sort_values(
    'post_count', ascending=False
)
print("\n",content_pattern.head())
# 15. Identify business 

# 1. Brand visibility: Which company attracts the most Reddit discussion?
brand_visibility = reddit_train.groupby('company').agg(
    total_posts=('id', 'nunique')
).sort_values('total_posts', ascending=False)

print("\n",brand_visibility)

# 2. Audience engagement: Which company's posts generate more comments and upvotes?
audience_engagement = reddit_train.groupby(['id', 'company'],observed=True).agg(
    total_comments=('num_comments', 'mean'),
    average_upvote_ratio=('upvote_ratio', 'mean')
).reset_index()

audience_comparison = audience_engagement.groupby('company',observed=True).agg(
    average_comments=('total_comments', 'mean'),
    average_upvote_ratio=('average_upvote_ratio', 'mean')
).round(2)

print("\n",audience_comparison)

# 3. Discussion quality: Which company receives more analytical discussion versus general discussion?
def classify_discussion(flair):
    flair = str(flair).lower()

    if any(word in flair for word in ['analysis', 'dd', 'research']):
        return 'Analytical'
    else:
        return 'General'


reddit_train['discussion_type'] = reddit_train['flair'].apply(
    classify_discussion
)

discussion_quality = reddit_train.groupby(
    ['company', 'discussion_type']
).size().unstack(fill_value=0)

print(f"\nDiscussion qiality")
print(discussion_quality)

# 4. Community differences: Which subreddits drive the most engagement for each company?

subreddit_engagement=reddit_train.groupby(['company','subreddit'],observed=True).agg(
    total_posts=('id', 'nunique'),
    total_comments=('num_comments', 'sum'),
    average_comments=('num_comments', 'mean'),
    average_upvote_ratio=('upvote_ratio', 'mean')
).round(2)


top_communities = subreddit_engagement.sort_values(
    ['company', 'total_comments'],
    ascending=[True, False]
).groupby(level=0,observed=True).head(5)

print(top_communities)

# 5. Brand perception signals: Are discussions more bullish, bearish, or neutral? Use cleaned flair categories and text analysis.
# For each insight, write:

# - Finding: What does the data show?
# - Evidence: Which KPI or analysis supports it?
# - Business implication: What could this mean for the company?

def classify_sentiment(flair):
    flair = str(flair).lower()

    if 'bullish' in flair:
        return 'Bullish'
    elif 'bearish' in flair:
        return 'Bearish'
    elif 'neutral' in flair:
        return 'Neutral'
    else:
        return 'Other'

reddit_train['sentiment_category'] = reddit_train['flair'].apply(
    classify_sentiment
)

brand_perception = reddit_train.groupby(
    ['company', 'sentiment_category'],observed=True
).size().unstack(fill_value=0)

print("\n",brand_perception)


# VISUALIZATION

# Community differences: Bar chart — top 5 subreddits by comments for each company.
top_communities.unstack(level=0)['total_comments'].plot(
    kind='bar',
    figsize=(10, 6)
)

plt.title('Top 5 Subreddits by Comments for Each Company')
plt.xlabel('Subreddit')
plt.ylabel('Total Comments')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Discussion quality: Stacked bar chart — analytical versus general posts by company.
discussion_quality.plot(
    kind='bar',
    stacked=True,
    figsize=(8, 5)
)

plt.title('Analytical vs General Discussion by Company')
plt.xlabel('Company')
plt.ylabel('Number of Posts')
plt.legend(title='Discussion Type')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Audience engagement: Grouped bar chart — average comments and upvote ratio by company.
audience_comparison.plot(
kind='bar',
figsize=(8,5),width=0.8
)
plt.title('audiance engagement in the company')
plt.xlabel('company')
plt.ylabel('Engagement')
plt.xticks(rotation=0)
plt.legend()
plt.tight_layout()
plt.show()

# Brand visibility: Bar chart — total posts by company.

plt.figure(figsize=(8, 5))
plt.bar(brand_visibility.index, brand_visibility['total_posts'])
plt.title('Brand Visibility by Company')
plt.xlabel('Company')
plt.ylabel('Total Posts')
plt.tight_layout()
plt.show()
