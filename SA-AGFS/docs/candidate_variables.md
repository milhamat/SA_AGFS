# Candidate questions (Supplementary Table S1)

Codes are those of the distributed files. Full wording, answer codes and the non-response codes set to
missing are given in Supplementary Table S1 and in `datasets_config.py`.

## Bangladesh DHS 2017-18, children's recode (d = 30)

| Code | Question | Code | Question |
|---|---|---|---|
| B4 | sex of child | V024 | division (region) |
| H2-H9 | vaccinations: BCG, DPT/pentavalent 1-3, polio 0-3, measles | V025 | urban / rural residence |
| H11 | diarrhoea in the last two weeks | V101 | de facto region of residence |
| H22 | fever in the last two weeks | V106 | mother's highest education level |
| H31 | cough in the last two weeks | V113 | source of drinking water |
| H34 | vitamin A in the last six months | V116 | type of toilet facility |
| M4 | breastfeeding status / duration | V136 | number of household members |
| M5 | months of breastfeeding | V137 | number of children under five in the household |
| M15 | place of delivery | V161 | type of cooking fuel |
| M19 | birth weight (kg, 3 decimals) | V190, V191 | wealth index quintile, wealth index score |
| V437 | mother's weight | V438 | mother's height |

M18 (size of child at birth) belongs to the preliminary dictionary of 31 questions but was not collected
in this round, hence d = 30. Outcome-defining measurements (HW2-HW73) are excluded.

## Thailand MICS 2022, children under five, harmonised analysis file (d = 19)

UB2 age of child (years); HL4 sex; UB9 health insurance; BD2 ever breastfed; BD3 still breastfed;
BD4 drank from a bottle with a nipple yesterday; BD7A plain water; BD7D infant formula; BD7E animal milk;
BD9 times solid/semi-solid food was eaten yesterday; IM11 ever vaccinated; melevel mother's education;
windex5 wealth quintile; HH6 area; HH7 region; HH7A province; DDS dietary diversity score; MDD minimum
dietary diversity (DDS >= 5); NutritionSupport nutrition-support indicator.

The preliminary pipeline used 29 candidates. The harmonised file does not contain 13 of them,
BD5 (ORS), BD6 (vitamin/mineral supplement) and BD8C, BD8D, BD8F, BD8G, BD8H, BD8I, BD8J, BD8K, BD8L,
BD8M, BD8N (food groups eaten yesterday); BD8E was not a preliminary candidate. It contains instead the
three derived variables DDS, MDD and NutritionSupport: 29 - 13 + 3 = 19.

## Indonesia SSGI 2024 (d = 24)

P901, P902, P903, P910, P913, P914, P915DK3, P915EK2, P915FK3, P915GK3 (pregnancy and birth block);
P801, P804, P807; P409_IBU, P410_IBU, P1503 (mother); P409_ayah, P410_ayah (father); P202, P203;
P501, P509 (water and sanitation); P602, P605. Labels follow Supplementary Table S1.
