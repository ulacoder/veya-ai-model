# 06h: a "see a doctor" zone for cataract

**Problem.** The cataract threshold is 0.81 and there was no doubt zone, so a photo with a 74% cataract probability was
reported as "no cataract". On CSDI (06f) only 41% of severe cataracts were flagged.

**Change.** Probabilities from 0.50 to 0.81 now give "see a doctor". The 0.81 threshold for "signs found" is unchanged,
so no photo that was flagged before is missed now. 0.50 is the point where the model considers cataract more likely than not;
it was not tuned on any data set.

**Cost, estimated.** Share of internal photos that would newly be referred, from the saved predictions of two of the three
models (ConvNeXt and ViT; EfficientNet predictions were not at hand, so this is an estimate, not the exact server value):

| Set | Photos | Newly referred |
|---|---|---|
| ODIR, validation | 986 | 1.4% |
| ODIR, test | 877 | 0.9% |
| Other sources, validation | 13,829 | 0.5% |
| Other sources, test | 11,614 | 0.5% |

**Gain.** The median probability of severe cataract on CSDI was 0.688 (06f), so at least half of the severe cases now get
"signs found" or "see a doctor" instead of 41%. CSDI motivated this change, so this is post-hoc and not a clean external test.

**Still to do.** Exact referral rate with all three models, and a second external cataract set.
