# Week-4 engagement clustering results

## 1. CLUSTERING SETUP

| Item | Value |
|:---|:---|
| Activity window | End of week 4 (VLE activity on day <= 27) |
| Eligible enrolments | 27,528 |
| Unique students | 24,835 |
| Enrolments clustered | 27,528 |
| Feature matrix | 27,528 rows (enrolments) x 6 columns (features) |
| Features used | active days, distinct resources, clicks in weeks 1-4 |
| Scaling | log(1 + x), then standardised (mean 0, standard deviation 1) |
| Method | K-means, 10 starts, random seed 42 |

*One row per enrolment still registered on day 27. Student IDs, final results and activity after day 27 are not clustering inputs.*

## 2. CLUSTER-COUNT COMPARISON

| k | Silhouette | Smallest cluster | Largest cluster |  |
|---:|---:|---:|---:|:---|
| 2 | 0.406 | 36.5% | 63.5% | highest silhouette |
| 3 | 0.312 | 15.3% | 44.4% | <- selected |
| 4 | 0.247 | 8.6% | 35.7% |  |
| 5 | 0.241 | 9.2% | 32.5% |  |
| 6 | 0.230 | 7.7% | 28.4% |  |

- **Silhouette** = -1 to 1; higher means the clusters are more clearly separated
- **Smallest/Largest cluster** = share of the clustered enrolments in that cluster

*Selected k = 3. k = 2 has the highest silhouette, but k = 3 was chosen because its profiles are more useful to tutors (see clustering/README.md).*

## 3. CLUSTER PROFILES (k = 3, medians by day 27)

| Cluster | Activity level | Enrolments | Active days | Resources | Wk 1 | Wk 2 | Wk 3 | Wk 4 |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Lowest | 4,217 (15.3%) | 2 | 4 | 0 | 0 | 0 | 0 |
| 2 | Middle | 11,100 (40.3%) | 9 | 18 | 16 | 14 | 26 | 10 |
| 3 | Highest | 12,211 (44.4%) | 22 | 41 | 95 | 85 | 107 | 79 |

*Values are medians in original units. Wk 1-4 = clicks in each teaching week. Active days and resources also count activity before the module started.*

*Activity level is relative, e.g. 'Lowest' = lowest recorded VLE activity of the clusters. A cluster describes a pattern of recorded engagement, not a judgement about a student.*

## 4. LATER OUTCOMES BY CLUSTER (descriptive comparison only)

| Cluster | Activity level | Enrolments | Pass or Distinction | Fail | Withdrawn |
|:---|:---|---:|---:|---:|---:|
| 1 | Lowest | 4,217 | 31.3% | 46.3% | 22.4% |
| 2 | Middle | 11,100 | 50.1% | 28.7% | 21.2% |
| 3 | Highest | 12,211 | 69.6% | 15.5% | 14.9% |

*Each percentage is out of all enrolments in that cluster (the Enrolments column), including later withdrawals, so each row adds up to 100% (allowing for rounding).*

*Final results were recorded after day 27 and were looked up only after the clusters were formed; they were not used to form them. They describe the groups and do not show that low activity causes a result.*

