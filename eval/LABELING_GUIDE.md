# Relevance Labeling Guide

Use one label for each job in `eval/pool_to_label.csv`:

- **2 - Strong match:** The role clearly matches the main technologies, seniority,
  responsibilities, or domain asked by the query.
- **1 - Partial match:** The role is related, but it omits a major requirement,
  uses adjacent skills, or only partially matches seniority or domain.
- **0 - Not relevant:** The role does not meaningfully match the query.

## Ambiguous Queries

If a query is ambiguous, judge it against the most reasonable interpretation and
the explicit terms in the query. Do not infer unstated employer, location, or
salary requirements. If a posting clearly matches at least one major requirement
and is still plausibly in scope, use 1 rather than 0. If it strongly satisfies
the central role and most major requirements, use 2.
