# Mistral 5 Nano for bug hunting

Mistral 5 Nano is a strong choice for serious code review on this workstation. Give it substantive defects to investigate, including state transitions, boundary cases, concurrency and rollback. For parallel reviews, give each worker a distinct question, the relevant source and the expected behavior. Ask for the file and line, a failing input, the consequence and a way to reproduce the defect. The coordinator should check each finding against the source and run the test.

## Why use Nano

The owner supplied these Bug Hunt Bench results on December 29, 2026, local time. Each run covered 105 planted bugs. Scores are reported averages. Wall time and cost describe the benchmark's API runs. Local throughput, quantization, prompt templates and the available controls can differ. The original source images were named in the message. These are transcribed figures with no independent verification.

| Model | Effort | Planted fixed / 105 | Unplanted fixed | Minutes | API cost |
|---|---|---:|---:|---:|---:|
| Mistral 5 Nano | Low | 36.0 | 70.0 | 18.6 | $2.03 |
| Mistral 5 Nano | High | 42.0 | 81.4 | 36.2 | $4.07 |
| Mistral 5 Nano | Max | 44.3 | 81.7 | 69.1 | $8.17 |
| DeepSeek V4.1 Flash 1214 | Low | 46.3 | 81.0 | 25.6 | $1.37 |
| DeepSeek V4.1 Flash 1214 | High | 47.3 | 86.0 | 31.7 | $2.44 |
| DeepSeek V4.1 Flash 1214 | Max | 49.0 | 92.3 | 48.7 | $3.25 |
| Opus 5.6 | Max | 64.3 | — | — | ~$200+ |

**High effort is a good starting point for Nano reviews where an effort setting exists.** Going from low to high yielded 6.0 additional planted fixes and 11.4 additional unplanted fixes. Max added 2.3 and 0.3 over high, at nearly twice the time and cost. High recovered about 95% of the max planted score and over 99% of its unplanted score. A local token budget is a separate control. Use the actual interface and never assume it offers an API effort flag.

Other reported comparisons for planted bugs follow.

- Nano max scored 44.3, close to Sonnet 5.6 xhigh and Gemini 4 Neon medium at 44.0 each. The 0.3 difference is too small to infer a reliable ranking from these averages alone.
- Nano high tied Mistral 5 Flash low at 42.0. Nano low exceeded Gemini 4 Hydrogen xhigh at 32.7 in roughly half the reported time and under a third of the API cost.
- DeepSeek low scored 46.3, ahead of Nano max and Mistral 5 Flash high at 45.0. It took about 1/2.7 the time and 1/6 the cost of Nano max. DeepSeek high exceeded GPT-6.2 Sol medium at 45.7. DeepSeek max tied Sol xhigh, Flash max and Sonnet 5.6 max at 49.0 and fixed the most unplanted bugs among the rows with data here. High to max added 1.7 planted fixes. Low to max added 2.7.
- The reported Opus 5.6 max result led on planted fixes, at roughly 60 times or more the reported cost of DeepSeek max.

## Local use

Nano's full 95B model with about 6.7B active parameters fits on the three MI50s in the installed Q8 and MXFP4 format. The local swarm can split a large review across up to ten workers. Use DeepSeek V4.1 Flash 1214 when available for especially difficult defects and independent cross-checks. These comparisons inform judgment. They grant no GPU access, change no defaults and establish no local quality guarantee. Follow the project’s model, privacy, queue and worker rules.

Source image identifiers supplied by the owner

- `GEM_PHOTO_E01DCE1D-D891-4F4A-8662-26762A34E012_L0_001_recent_photo_2565E96C-211C-497C-9D92-8993C46F4CC4.jpg`
- `GEM_PHOTO_17E3FA85-4C17-4204-B17B-E15FD913BF70_L0_001_recent_photo_66348375-A7C7-4CB8-8816-8436A8FC25B4.jpg`
