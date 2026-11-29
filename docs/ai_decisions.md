## 1. Counting organizations in the MOVEit records

[View my question and Gemini’s response](First_response.pdf)

**My decision:** I counted two named organizations, CenterPoint Energy and Delta Airlines. Both records mention MOVEit, but the exact campaign count is uncertain. I modified Gemini’s advice about dates because Delta’s `reported_date` is blank. I would include Delta in the organization count and mark its report date as missing.## 1. Counting organizations in the MOVEit records

[View my question and Gemini's response](First_response.pdf)

I accepted Gemini's recommendation to count two named organizations: CenterPoint Energy and Delta Airlines. Both records mention MOVEit, but the records alone do not establish the number of distinct campaigns.

I modified the dating rule because Delta's reported_date field is blank. I would count Delta as an affected organization and mark its report date as missing. I would leave it out of a chart grouped by report date.

## 2. Choosing a year field for the trend chart

[View my question and Gemini's response](Second_response.pdf)

I chose the dataset's `year` field for my annual record count. Only 218 of
1,260 records assigned to 2024 had a `reported_date` (17.3%), compared with
all 1,670 records assigned to 2025 (100%). Using the dataset year keeps
records with missing report dates in the analysis.

I accepted Gemini's calculation that the dataset contains 32.5% more
records assigned to 2025. I rejected its explanation about improved logging
because my table measures date availability and does not establish why it
changed. These counts also do not establish how many distinct campaigns
occurred or whether cyberattacks became more frequent.
## 3. Checking expected counts and campaign independence

[View my question and Gemini’s response](Third_response.pdf)

I asked Gemini what to check before comparing event types across 2024 and
2025. I accepted its advice to inspect expected counts and consider whether
one campaign could contribute several records. All eight expected counts
exceeded five, so I used Pearson’s chi square test for this supplemental
comparison.

I treated a shared actor or date as a reason to review records individually.
Those details alone were insufficient to merge records into one campaign.
I found no documented campaign identifier, so I kept the dataset record as
my unit of analysis and treated the p value as exploratory.

I applied the same checks to my main U.S. industry comparison. Three
expected counts were below one, so I used a Monte Carlo test with 10,000
resamples. That addressed the sparse counts. Records from the same campaign
could still influence the result.

## 4. Preventing leakage and evaluating the models

[View my question and Gemini's response](Fourth_response.pdf)

I accepted the recommendation to train on 2014 through 2023, fit the
categorical encoder using only training records, and reserve 2024 for final
evaluation. I chose industry, actor type, and year as inputs and excluded
descriptions and event subtypes that could reveal the recorded event type.

I modified Gemini’s recommendation about metrics. I will report both
accuracy and macro F1, then use the confusion matrices to see which of the
three event types each model confuses. I also distinguished a tree
memorizing rare training examples (overfitting) from the use of information
unavailable at prediction time (leakage).