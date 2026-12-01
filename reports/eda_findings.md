# EDA inferences

so here i checked every feature against approved vs denied to see if it actually affects the approval or not. overall around 82% loans are approved and 18% denied so anything far from 18% denial means the feature is doing something

---

## Loan amount
small loans get denied the most like under 100k almost 1 in 3 is denied (33%) and as loan amount goes up denial keeps going down and after 300k it just stays around 10-12%. this is mostly because people taking big loans usually have more income and better profile

**not dropping because** denial goes from 33% to 10% so it clearly matters

## Applicant age
25-34 age group has lowest denial (13%) and after that denial keeps increasing with age, above 74 its 27% which is like double. older people mostly have retirement income or lower income so thats probably why

**not dropping because** there is a clear trend. but age is a protected thing in lending so will check it again in fairness audit

## Loan type
FHA has highest denial (21.5%) and VA and USDA are lowest (12-13%). FHA is for people with low credit score and small down payment so more borderline people apply. VA and USDA are government backed so lender risk is less. USDA is only 0.7% of data but thats still 45k rows so its fine

**not dropping because** almost 10% difference between types

## Loan purpose
purchase has lowest denial (12.6%) then refinance (17%). cash-out refi, improvement and other are denied like 30-36% of time because people are taking money out of house equity or using it for other stuff which is more risky for bank. dropped the N/A ones because they were only ~1300 rows

**not dropping because** denial is almost 3x different between purposes, one of the strongest features

## Lien status
second lien gets denied almost double than first lien. second lien is paid only after first mortgage is paid so bank gets less back if person defaults

**not dropping because** big difference. it overlaps with loan purpose a bit though

## Loan term
30 year loan is the most common (76%) and has lowest denial (14%). 20-30 year (not exactly 30) has highest denial 38%. i checked if its because of second liens but its not so reason is not clear

**not dropping because** the difference is big even if pattern is not straight line

## Income
very clear pattern more income = less denial. under 50k gets denied 43% and above 250k only 9.5%. biggest jump is between under 50k and 50-75k

**not dropping because** one of the strongest features

## Debt to income ratio (DTI)
between 20-50% denial is low and almost flat (~11-13%) but after 50% it jumps a lot, 50-60% is 31% and above 60% is 89% denied which is crazy. banks usually dont allow more than 43-50% dti. under 20% also has little higher denial (22%) not sure why

**not dropping because** strongest feature so far specially above 50%

## Combined loan to value (CLTV)
at first it looked weird because higher CLTV had lower denial. then i checked and its because of loan purpose, high CLTV loans are mostly home purchase (which has low denial) and low CLTV are mostly cash-out and improvement (high denial). when i checked inside same loan purpose, higher CLTV = more denial which makes sense. cash-out refi above 100% CLTV is denied 95% of time

**not dropping because** inside same loan purpose it still adds info

## Property value
under 150k properties are denied 45% of time which is double the next range. after 250k it flattens at 13-16%. probably linked with income and loan amount and manufactured homes

**not dropping because** clear difference for cheap properties, will check correlation with loan amount and income later

## Occupancy type
96% are main home. second home has lowest denial (15%) because people buying second home already own one so they are richer. investment is little higher (20%) because rentals are more risky

**not dropping but** difference is small (under 5%) so it will probably be a weak feature

## Construction method
manufactured homes are denied 51% vs 16% for normal site built homes, thats 3x. manufactured homes lose value over time, many are on rented land and buyers usually have less income

**not dropping because** one of the strongest features

## Co-applicant
with co-applicant denial is 14% and without its 21%. two incomes means lower dti and 2 people responsible for paying

**not dropping because** clear difference and both groups are big (2.6M+)

## State
denial goes from ~13% (AK, ND, MA) to ~29% (LA, MS). southern states have highest denial and northern/midwest have lowest. probably because of income levels and more manufactured homes in south. GU and VI have too few loans to trust

**not dropping because** more than 2x difference between states. but state can be proxy for race so will check in fairness audit

## Income missing
surprisingly missing income has LOWER denial (12% vs 18.5%). i checked and 80% of missing income rows are refinance, these are streamline refinance (FHA streamline, VA IRRRL) where bank doesnt check income again because person already pays the loan

**not dropping because** it shows a separate safer group of loans and it is known before the decision so its safe to use

---

# Outlier analysis (box plots)

did box plots for loan amount, income and property value to compare approved vs denied

## what i saw
- denied people have lower values in all 3. like median loan amount for denied is around 170k and for approved its around 280k, same thing for income and property value. this matches what the bar charts showed that small loans, low income and cheap homes get denied more
- but the boxes overlap a lot so many denied people also have normal income and loan amount. so no single feature can tell approved and denied apart, model will have to use features together
- all outliers are only on the high side (big loans, high income, expensive homes). the thick black line above the whiskers is actually thousands of outlier dots on top of each other and they all stop at same height because we already capped values at 99th percentile in cleaning

## what to do about it
- not removing outliers because they are real people (rich applicants) not data errors. the impossible values like $999 billion loan were already capped in cleaning
- tree models like LightGBM and XGBoost dont care about outliers so nothing to do for them
- only if i use logistic regression then these 3 columns are very skewed (long tail upwards) so will do a log transform (np.log1p) in preprocessing

---

# Bivariate analysis (correlation heatmap + scatter plots)

used spearman correlation because the data is skewed and has outliers

| pair | correlation |
|---|---|
| loan amount - property value | 0.69 |
| income - property value | 0.66 |
| income - loan amount | 0.58 |
| loan amount - loan term | 0.49 |
| income - dti | -0.28 |
| cltv - property value | -0.27 |
| everything else | below 0.3 (weak) |

## multicollinearity (features carrying same info)
- loan amount, income and property value are all connected to each other (0.58-0.69). makes sense because rich people buy expensive houses and take bigger loans
- but none of them is above 0.8 so they are NOT duplicates, each one still has its own info so keeping all 3
- dti, cltv and loan term are mostly separate from the others so no problem there
- for tree models (LightGBM/XGBoost) this level of correlation doesnt matter. if i use logistic regression i should keep an eye on loan amount, income and property value together

## what scatter plots showed
- loan amount vs property value has a clear upper edge like a diagonal line, because loan is almost never more than the house value. so loan amount is basically "a part of property value"
- income vs property value and loan amount vs income go up together but very spread out, so lots of variety
- red dots (denied) are mostly packed in the bottom left (small loan, low income, cheap house) which matches the bar charts
- there are straight horizontal and vertical lines of dots at the edges, thats because of capping at 99th percentile in cleaning, not real pattern

## ideas for new ratio features
- **loan to income** = loan_amount / (income * 1000), how many years of income the loan is. banks really care about this and it combines 2 correlated features into 1 useful one
- **property to income** = property_value / (income * 1000), how expensive the house is compared to what the person earns
- **loan to property** = loan_amount / property_value, how much of the house is borrowed. but this is almost same as cltv so need to check correlation with cltv before keeping both
- (income is in thousands so multiplying by 1000 to match dollars)

---

# Categorical vs categorical (crosstab + Cramér's V)

cramers v is like correlation but for categories, 0 means no relation and 1 means both columns have the same info

## loan purpose vs lien status
| loan purpose | first lien | second lien |
|---|---|---|
| purchase | 96.5% | 3.5% |
| refinance | 94.3% | 5.7% |
| cash-out refi | 75.6% | 24.4% |
| improvement | 30.7% | 69.3% |
| other | 29.7% | 70.3% |

purchase and refinance are almost all first lien but improvement and other are mostly second lien (~70%). cramers v is 0.56 which is the strongest pair. so these 2 overlap a lot, thats why both had high denial for the same groups. but 0.56 is not 1 so lien status still adds some info (like cash-out refi is split 76/24)

## loan type vs construction method
| loan type | manufactured | site-built |
|---|---|---|
| conventional | 8.0% | 92.0% |
| FHA | 4.9% | 95.1% |
| USDA | 4.0% | 96.0% |
| VA | 3.1% | 96.9% |

all loan types are mostly site built. conventional has a bit more manufactured homes (8%) but difference is small, so these 2 are basically separate

## cramers v heatmap (all pairs)
| pair | cramers v |
|---|---|
| loan purpose - lien status | 0.56 |
| loan type - lien status | 0.24 |
| loan purpose - applicant age | 0.19 |
| construction method - state | 0.18 |
| everything else | below 0.15 |

- only loan purpose and lien status have a real overlap, everything else is weak
- construction method - state (0.18) matches what i thought before that some states (mostly south) have more manufactured homes
- loan purpose - age (0.19) small link, older people probably do more refinance and cash-out

## decision
- no categorical feature is a duplicate (nothing close to 1) so keeping all of them
- for tree models the overlap between loan purpose and lien status is fine. for logistic regression could think about combining them into one feature like "purpose + lien" but not needed for now

---

# Numeric vs categorical (box plots)

did box plots of a number column for each category to see if some features are hiding behind others (confounding)

## income by loan type
median income: conventional 114k, VA 107k, FHA 91k, USDA 76k. FHA and USDA people earn less, and those programs are made for lower income people. so part of FHA higher denial is probably just because of lower income

## cltv by loan purpose
median cltv: purchase 90%, refinance 77%, cash-out 70%, other 63%, improvement 59%. purchase has the highest cltv by far. this confirms what i found before that the weird "high cltv = less denial" thing was because high cltv loans are mostly purchases

## income by construction method
median income for manufactured homes is 66k vs 108k for site built. so manufactured home buyers earn a lot less, which is part of why they get denied 51% of time. but construction method still matters on its own because the house itself is weaker collateral

## dti by loan type
median dti: FHA 45%, VA 41%, conventional 39%, USDA 37%. FHA people have the highest debt compared to income, another reason FHA has highest denial. FHA and VA boxes go up to 55% while conventional mostly stays under 45%, because government loans allow higher dti

## loan amount by lien status
median loan for first lien is 305k and for second lien only 55k, huge difference. second liens are small extra loans on top of the main mortgage. so small loans having high denial is partly because many of them are second liens

## income by age
median income goes up till 35-54 (around 120k) and then comes down, <25 is 73k and >74 is 75k. so the high denial for older people is probably because of lower income after retirement, not age itself. good for fairness audit, need to check if age still matters after income is the same

## overall
- lot of features are connected through income: FHA, manufactured homes, young/old age, small loans all have lower income and higher denial
- this doesnt mean dropping them, each still has its own info. but in the model income will explain part of their effect
- important for fairness check later: compare denial for same income level across age groups

---

# ⚠️ Features that can leak the result (should NOT go in the model as is)

## DTI missing ⚠️
missing DTI has higher denial (26% vs 18%). HMDA only asks to report DTI if bank actually used it, so if application got denied early for something else (like bad credit) DTI was never calculated. so missing value can be because of the decision itself which is leakage

**decision:** will train model with and without it and compare. if score drops only a little then remove it

## CLTV missing ⚠️⚠️
missing CLTV is denied 45% vs 17% when reported, almost 3x. same reason as DTI, bank never calculates CLTV if the application is already denied early. this is the most risky one because the gap is so big, model can just learn "CLTV missing = denied" which wont work on new applications where decision is not made yet

**decision:** most likely remove it from the model, will confirm by comparing with and without

## Race, sex, ethnicity (derived_race, derived_sex, derived_ethnicity) 🚫
these are not leakage but they are protected attributes. using them in a lending model is illegal and unfair

**decision:** never use in model, only keep for fairness audit

---

# Final decisions after EDA

## features i am keeping for the model
- **numeric:** loan_amount, income, property_value, combined_loan_to_value_ratio, debt_to_income_ratio, loan_term
- **categorical:** loan_type, loan_purpose, lien_status, occupancy_type, construction_method, applicant_age, state_code
- **binary:** has_coapplicant, income_missing
- **new ratio features:** loan_to_income, property_to_income

no feature got dropped for being useless, every one of them showed some difference in denial rate in the eda

## features i am dropping from the model
- **debt_to_income_ratio_missing and combined_loan_to_value_ratio_missing** because of leakage (see below)
- **derived_race, derived_sex, derived_ethnicity** because they are protected attributes (fairness)
- **loan_to_property** (new feature i tested) because its 0.77 correlated with cltv so its almost the same thing

## leakage decision
- removing the dti missing and cltv missing flags from the main model. HMDA only fills dti and cltv if the bank actually used them, so missing usually means the application was already denied for some other reason. for a new application the decision is not made yet so this signal wont exist
- keeping the filled values of dti and cltv (mean/median), only the missing flags are removed
- income_missing is safe to keep because it shows streamline refinance loans which is known when someone applies
- extra check for readme: train once with and once without these 2 flags, if score is much higher with them then it proves the leakage

## new ratio features test
| feature | formula | denial % from lowest to highest group | decision |
|---|---|---|---|
| loan_to_income | loan_amount / (income * 1000) | 23.7, 17.4, 13.5, 13.3, 23.4 | keep |
| property_to_income | property_value / (income * 1000) | 20.9, 13.8, 13.3, 14.8, 28.6 | keep |
| loan_to_property | loan_amount / property_value * 100 | 25.1, 17.3, 14.6, 14.1, 20.3 | drop (0.77 with cltv) |

- both kept ratios have a U shape, denial is high at both ends. borrowing too much compared to income is risky and very small loans are mostly second liens which also get denied more. tree models can handle this kind of pattern
- typical loan is around 2.5x yearly income and typical house is around 3.5x yearly income

## fairness plan
- race, sex and ethnicity will NOT be used for training
- but keeping them in a separate table (same rows as the data) so after the model predicts i can check if approval rates and errors are fair across groups
- when splitting train/test, split this table too so rows still match
- state_code and applicant_age are allowed features but they can act like a proxy for race and age, so will check them also in the fairness audit
