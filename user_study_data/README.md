# Study Data

The dataset consist of 327 queries distributed across 240 search sessions, each associated with a user. Queries are relatively long, with an average length of 7.78 words after removing duplicates. Most sessions are short: 184 sessions consist of a single query, while only a small fraction contain multiple queries, with a maximum of six queries per session. Regarding user behavior, query reformulation is limited. The mean number of distinct queries per user is 1.32, with a median of one, and 90% of users issue no more than two unique queries, indicating limited exploration and reformulation within the dataset.

Dataset obtained upon request to Elsweiler et al.

This repository contains **6 CSV files** with information related to a study on the review of fake articles, users' search behavior, and their final evaluations.

## Available Files

### 1. `source-articles.csv`

Contains information about the articles analyzed in the study, including the URL, headline, first paragraph, and full text.

**Fields:**

* `url`: article URL
* `headline`: article headline
* `first_para`: first paragraph of the article
* `full_text`: full article text

---

### 2. `User.csv`

Contains the mapping between users, the article they reviewed, and the review mode used.

**Fields:**

* `_id`: record identifier
* `article`: URL of the reviewed article
* `condition`: article review mode (no *boost*, using their own words, reading the first paragraph, reading the full article, or running multiple *queries*)
* `created_at`: record creation timestamp
* `prolific_id`: user identifier on Prolific
* `window_width`: browser window width

---

### 3. `Demographic.csv`

File containing demographic and descriptive characteristics of each user.

**Fields:**

* `_id`: record identifier
* `user_id`: user identifier
* `age`: age
* `gender`: gender
* `education`: education level
* `occupation`: occupation
* `ideology`: ideology
* `part_of_life`: relevance of the study to the user's life
* `ask_friends`: whether the user asks friends
* `easier_work`: perceived ease of the task
* `seen_boost`: whether the user has seen *boosts*
* `trouble_finding`: difficulty finding information
* `familiarity_cache`, `familiarity_hashtag`, `familiarity_jpg`, `familiarity_malware`, `familiarity_phishing`, `familiarity_rss`: familiarity with technical concepts
* `created_at`: record creation timestamp

---

### 4. `SearchResults.csv`

Contains search results obtained from the Bing search engine. It includes 3,286 results corresponding to 296 unique *queries*, with up to 10 results per *query*.

**Fields:**

* `_id`: record identifier
* `user_id`: identifier of the user who performed the search
* `created_at`: search timestamp
* `query`: search query used
* `name`: result name
* `position`: position in the SERP
* `snippet`: preview text shown in the SERP
* `url`: result URL

---

### 5. `PageVisit.csv`

Records the pages visited (*clicks*) by users from the search results.

**Fields:**

* `_id`: record identifier
* `user_id`: user identifier
* `created_at`: click timestamp
* `name`: name of the visited result
* `position`: result position in the SERP
* `snippet`: preview text
* `url`: visited URL

---

### 6. `PostEvaluate.csv`

Contains the final evaluation performed by each user after completing the study.

**Fields:**

* `_id`: record identifier
* `user_id`: user identifier
* `created_at`: evaluation timestamp
* `veracity_categorical_post`: categorical veracity assessment
* `veracity_ordinal_post`: ordinal veracity assessment

---

## Notes

* All files are provided in CSV format.
* The `user_id` field allows linking information across the different files.
* Timestamps are stored in the `created_at` field.
