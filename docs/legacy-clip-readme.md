# Historical CLIP benchmark

The original ClauseTrap implementation used a CLIP text encoder with custom LoRA layers. The archived run is recorded in [legacy-clip-metrics.json](legacy-clip-metrics.json). Its aligned stage reported **0.7889 binary F1**, **0.7222 micro F1**, and **0.7485 macro F1** on the reported 1,607-clause test split.

The original methodology, code, and figures are available in the [pre-migration revision](https://github.com/velagapudirushi/clause-trap-ai/tree/0bf7fce). These results describe that implementation. The active deployment and its evaluation use the DistilBERT PEFT bundle.
