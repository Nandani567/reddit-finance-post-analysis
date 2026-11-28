#    Reddit financial post

##  Introduction
this dataset is a reddit financial post where we read the post about finance of the company apple in this dataset i study about the finance 
post about the company is real or number of comment on the post. 

## DATASET SOURCE: 
 **platform**: Hugging face


**Dataset Name:** Reddit financial posts

---

### Dataset Understanding & Exploration 

**Rows & columns** : (12046, 14)


**column name**:

 ['id', 'title', 'text', 'created_utc', 'created_datetime', 'author', 'score', 'num_comments', 'upvote_ratio', 'flair', 'permalink', 'url', 'subreddit', 'company']


**Data type**: Object & float64 


**Missing column**: text & flair 

1. *text count*: 2049

2. *flair count*:  4290


---
---

### Data cleaning and Prepration 

*Data type conversion* 

- **created_utc** (float64) -->     *datetime64[ns, UTC]*

- **created_datetime** (object) -->  *datetime64[ns]*

- **flair** (object) --> *category*

- **subreddit** (object) --> *category*

- **company** (object) -->  *category*


**Inspect Missing Values**
        
| **Count** | **Percentage** |
|---:|---:|
| 2049 | 17.01% |
| 4290 | 35.61% |

**After removing text and flair missing values**

|*Both missing*|  626|
|--:|--:|
Only text missing:1423

Only flair missing 3664

Neither missing: 6333

Original records: 12046

Training records: 6333

Removed from training: 5713


---

There are three companies unique value 

- Tesla 

- Apple 

- Microsoft 

**Find duplicate id in the rows company have similar posts duplicate id**

*Some company have same finance post so they have the same if but there score and metrics are different so removing them is not beneficial for the data analyzing*



**To identify duplicate records, I grouped the dataset by the `id` column and calculated the number of unique values in selected columns.**

**code**
```
duplicate_check=reddit_train.groupby('id').agg(
    records=('id','size'),company=('company', 'nunique'),
    titles=('title', 'nunique'),
    subreddits=('subreddit', 'nunique'),
    scores=('score', 'nunique')
)
```

###   Text missing count
find the missing text and title value if they use this `''` so titles have zero  missing count but text have 2 missing count 


<!-- Which company has the highest discussion volume?



Which company receives the most comments?



Which company has the highest average score?



Which company has the highest upvote ratio? -->
---

## Business KPI(key performance indicator)
KPI is used to find business insight and metrics ask question why this happen how it work.


1. Find overall KPI's like total record of dataset ,total comments, posts average score and all


**How to analyze company performance ?**

To analyze company performace find the total comments average score ,average comments , total posts and average of the upvote ratio.

- Apple has the high post 
- tesla has thr hig comments 

**Analysis Company wise subreddit performance**

*Subreddit performance based on company wise*

- wallstreetbets for apple total comments 28604 stock market with high post in ValueInvesting  is 236. 

- Microsoft - wallstreetbets have high comment 26984 and high posts in value Investing 228.

- In tesla wallstreetbets have 37901 comments and highest post is personal finance is 221.


**Monthly Performance of the company**

- Tesla has the most post in month with highest comment and average score.

- In a month Apple and microsoft have low post and less comments with low average score.


**Which company have the post engagement ?**
- Apple have the high posts
- Microsoft have more comments 

So, Apple have more post enegagement

**Which company have more engagement ?**

**Apple have more comments on there post and it has more engagement.**

**Content patterns by company and flair**

*Discussion is the importent pattern in the content most company use this pattern to count the post.*

**Brand visibility: Which company attracts the most Reddit discussion?**

*Tesla have more comments than other company and there upvote ratio so tesla visiblity is more than other company.*

**Which company engage the more audiance ?**

*Tesla have more comment on the wallstreetbets subreddit average comment is 219 and there upvote is 0.85 so basically tesla enagage audiance more.*

---



## VISUALIZATION 
**Library:** **Matplotlib**

1. **Top 5 comments on subreddit for the company**


2. **What type of discussion happen in the posts genral or analytical ?**

4. **from which company audiance engage more?**

5. **Which brand have visiblity?**

