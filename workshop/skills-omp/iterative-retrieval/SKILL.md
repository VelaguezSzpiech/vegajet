---
name: iterative-retrieval
description: Refine a narrow code search when an agent lacks task context.
metadata:
  origin: ECC
---
# Iterative retrieval

Start with relevant filenames, symbols and public error terms. Read the candidate definitions and their callers.
Identify the missing evidence. Refine the search with the repository's actual terms.
Stop when the task has sufficient context. After three unsuccessful passes, report the exact missing item.
Do not guess an API or send an entire repository to a delegate.

A delegate receives the outcome, working directory, relevant paths, constraints and acceptance checks.
It reads only the files needed for that task. It returns file references and observations, not invented results.
Keep private code and internal context out of public search.
