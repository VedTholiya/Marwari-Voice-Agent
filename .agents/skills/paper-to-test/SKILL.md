---
name: paper-to-test
description: Turn a specific ML paper, preprint or research claim into one falsifiable experiment with a matched baseline, an inexpensive pilot and a decision rule.
---

# From a paper to a test

Find the precise claim the user wants to test. If only a topic is provided, look for primary sources using available search tools and select one whose inputs can be obtained. Respect an offline-only request. Do not treat a search snippet as the paper.

1. Cite the original and locate the claim by table, figure, section or page. Identify dataset, model, comparison, metric, reported uncertainty and any omitted detail. Say when evidence is abstract-only.
2. Frame a prediction that could fail. Separate a faithful reproduction from a smaller adaptation. Specify the one variable to change, a negative control, and what stays fixed, including prompt, decoder, data revision and seeds where applicable.
3. Design the smallest useful CPU check. Freeze the split and primary metric before comparing alternatives. For speech, protect speaker boundaries, separate genuine ASR errors from hand-made noise and verify the source language independently of its region label.
4. Give a decision rule for continuing, a reason to abandon the idea, and one alternative explanation. Mark approximate costs and cite their assumptions. A small pilot can validate the protocol without supporting population claims.
5. Return a short experiment card with one runnable next step when the repository permits it. If implementation is requested, use local fixtures first. Distinguish commands actually run and their logs from proposed commands. Leave paid jobs and external writes to the user's explicit scope.
