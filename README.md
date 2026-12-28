# AI engineer projects

Thirteen small projects from the career path *AI Engineer* on Codecademy. The first half trains and measures models, the second half builds apps around language models. The project ideas come from the course. The code is written from scratch, and none of the course's files are in here.

[![Tests](https://github.com/Hakimi404/ai-engineer-projects/actions/workflows/tests.yml/badge.svg)](https://github.com/Hakimi404/ai-engineer-projects/actions/workflows/tests.yml)

## Setup

Python 3.12:

```
pip install -r requirements.txt
pytest
```

Run all commands from this folder. The first run takes longer, because data and models are downloaded.

## Machine learning

A graphics card is used if there is one, but it does not have to be a big one: these numbers come from a GeForce GTX 1650. Every model was trained only once, so do not read too much into small differences.

| Project | Question | Run it |
|---|---|---|
| [Neural networks](neural_networks) | MLP or ResNet for digits? Which network predicts power use best? | `python -m neural_networks.digits`<br>`python -m neural_networks.power` |
| [CLIP on CIFAR-10](clip_cifar10) | How much does a compressed picture hurt CLIP? | `python -m clip_cifar10.compare` |
| [Carbon footprint](carbon_footprint) | What does generated text cost in energy? | `python -m carbon_footprint.measure`<br>`python -m carbon_footprint.decoding "The train to Hamburg"` |
| [Frankenstein](frankenstein_finetuning) | Can a small model learn Mary Shelley's style? | `python -m frankenstein_finetuning.finetune` |
| [Banking intent](banking_intent) | What does a bank customer want? | `python -m banking_intent.train` |
| [LLM benchmark](llm_benchmark) | How good is DistilBERT at sentiment and questions? | `python -m llm_benchmark.benchmark` |
| [Recommender analysis](recommender_analysis) | Which version earns the most, and is it fair? | `python -m recommender_analysis.analyze` |

### Results

**Digits.** The ResNet wins by about one percentage point. For that it needs 47 times as many parameters and 13 times as long. For plain digits, the small network is good enough.

| Model | Parameters | Test accuracy | Training |
|---|---|---|---|
| MLP | 235,146 | 97.9 % | 5 epochs, 14 s |
| ResNet18 | 11,172,810 | 99.0 % | 2 epochs, 189 s |

**Power use in the next hour.** A forecast is only worth something if it beats a lazy guess. All three networks do, but "the same as the last hour" is surprisingly hard to beat. Which of the three you take hardly matters.

| Method | Mean error |
|---|---|
| Same as 24 hours ago | 0.525 kW |
| Same as the last hour | 0.381 kW |
| GRU | 0.345 kW |
| RNN | 0.344 kW |
| LSTM | 0.339 kW |

**Recommender.** Version 2.0 sells the most and still earns hardly more than 1.1, because its AI costs are 12 times as high as in version 1.0. It also shows people in the South fewer recommendations (48.7 % instead of 57.3 % on average). The shop data is invented and this bias was put in on purpose, to see if the analysis finds it. It does.

Version 1.1 really earns more per visit than 1.0 (95 % interval: +0.02 to +0.16). Whether 2.0 earns more than 1.1 is open: the interval goes from -0.08 to +0.09.

| Version | Conversion | Profit | Return on AI cost |
|---|---|---|---|
| 1.0 | 4.4 % | 11,291 | 5,632 % |
| 1.1 | 5.2 % | 13,014 | 2,173 % |
| 2.0 | 5.8 % | 13,127 | 547 % |

**Still open:** CLIP, carbon footprint, Frankenstein, banking intent and the LLM benchmark have not been run in full yet, so there are no numbers for them. So far their code was only tried with tiny random models. Each script saves its numbers in a `results.json` next to it.

## Apps with language models

| Project | What it does | Run it |
|---|---|---|
| [Recipe blog](recipe_blog) | Writes a blog post from what is in the kitchen | `python -m recipe_blog.generate --have "rice, eggs"` |
| [Meal planner](meal_planner) | Drafts, checks and improves a meal plan in a loop | `python -m meal_planner.planner --days 5 --budget 60` |
| [Quiz generator](quiz_generator) | Two LangChain steps: a question, then its answer | `python -m quiz_generator.quiz "Photosynthesis"` |
| [Writing assistant](writing_assistant) | Chat that edits a company handbook with tools | `streamlit run writing_assistant/app.py` |
| [Trip planner](trip_planner) | Agent that plans trips with real places on a map | `streamlit run trip_planner/app.py` |
| [Image dashboard](image_dashboard) | Compares ViT and ResNet-50 on your picture | `streamlit run image_dashboard/app.py` |

The image dashboard needs no key. The others need one, set as an environment variable:

- `OPENAI_API_KEY`, and optionally `LLM_MODEL`. With `OPENAI_BASE_URL` they also work with other services that use the same API, for example a local Ollama (`http://localhost:11434/v1`).
- `GOOGLE_API_KEY` for the quiz generator.

**These apps have not run with a real language model yet.** The tests use prepared answers instead. Only the map and travel guide lookups of the trip planner were tried out live.

A language model sounds sure of itself even when it is wrong, so the apps do not simply believe it:

- The meal planner adds up the costs and looks for allergens with normal code. The trip planner only accepts places that a search really returned.
- If a tool fails, a plan breaks a rule or an answer is not valid JSON, the model gets another try.
- After a few rounds it is over. Then the app says what is still wrong instead of hiding it.
- The writing assistant keeps the previous text of every section, so a bad edit can be undone. The recipe blog does not save a page with hidden code in it.

The allergen check compares words with a short list. It knows that cheese contains milk and that coconut milk does not, but it does not know every food. Do not rely on it with a real allergy.

## Data

[MNIST](http://yann.lecun.com/exdb/mnist/), [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), [household power consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) (UCI, CC BY 4.0), [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) (CC BY 4.0), [SST-2](https://huggingface.co/datasets/stanfordnlp/sst2), [SQuAD](https://huggingface.co/datasets/rajpurkar/squad) (CC BY-SA 4.0), *Frankenstein* from [Project Gutenberg](https://www.gutenberg.org/ebooks/84). Places are from [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (ODbL), travel guides from [Wikivoyage](https://en.wikivoyage.org) (CC BY-SA). The shop data is invented.
