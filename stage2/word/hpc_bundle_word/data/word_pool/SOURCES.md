# Word-pool source lists (fetched 2026-09-14 17:45Z by the agent; reference copies, frozen by Job W-A)

| file | source URL | lines | sha256 (see sha256.txt) | official-400 secrets contained |
|---|---|---:|---|---:|
| wordle-answers-alphabetical.txt | https://gist.githubusercontent.com/cfreshman/a03ef2cba789d8cf00c08f767e0fad7b/raw/wordle-answers-alphabetical.txt | 2 315 | 5209b35f... | 382 |
| wordle-allowed-guesses.txt | https://gist.githubusercontent.com/cfreshman/cdcdf777450c5b5301e439061d29694c/raw/wordle-allowed-guesses.txt | 10 657 | 99be2e38... | 15 |
| valid-wordle-words.txt | https://gist.githubusercontent.com/dracos/dd0668f281e685bad51479e5acaadb93/raw/valid-wordle-words.txt | 14 855 | ba86911a... | 397 |

Official secrets not in any list: INDUC, JACHT, STRID.  Letter statistics vs the 400 official words (repeated-letter rate 0.292,
top-10 letter-frequency L1 = 0): answers minus official (1 933 words) 0.329 / 0.061; allowed-only 0.366 / 0.169; NYT valid 0.372 / 0.151.
Per official vocabulary, 90-100 % of the words are answer-list words.  -> Stage-2 plan D1: pool = answers list minus the official words.
