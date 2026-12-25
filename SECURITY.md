# Security

Report a vulnerability privately to the maintainer of the repository, not in a public issue.

## Threat model

**Protected:** each account's data, models and conclusions; credentials; the integrity of recorded
experiments; the machine itself.

**Assumed hostile:** every uploaded file, every name and label, every request, and other accounts on
the same installation. **Assumed trusted:** the operator, the host, the database and the packages in
the dependency list.

| Threat | Defence |
|---|---|
| Running uploaded code | There is no way to upload code or serialised models. Only CSV is accepted; models are retrained from a validated recipe or represented by their predictions. Checkpoints are NumPy arrays read with pickling disabled |
| Malicious files that exploit or exhaust a parser | Files are only parsed in a child process with limits on memory, CPU, time, file size and open files. It gets no database address and no cloud credentials. Row and column limits apply while reading |
| Reading or changing another account's data | Every lookup goes through one ownership check that answers "not found". A test walks every route in the API description as a second user |
| Stolen database | Passwords are stored with scrypt, sessions and API keys as SHA-256 hashes of random 256-bit tokens |
| Password guessing | Failed sign-ins are limited per account and address, with a wider limit per account. A stranger cannot lock the owner out from elsewhere |
| Forged requests from other sites | `SameSite=Strict` cookies plus a required custom header on every change |
| Script injection | React escaping, and a content policy with a fresh nonce per page. Reports escape names from data |
| Spreadsheet formulas in templates | Cells that begin like a formula are defused, and restored on upload |
| Path tricks | Files are stored under their SHA-256. User-supplied names never become paths |
| One account using all capacity | Limits on request size before anything is parsed; quotas for storage, active jobs, job memory and job time |
| Quietly edited results | Experiment records form a hash chain that is checked on every read |

## Known limits

- **The child process is not a virtual machine.** It has the worker's user rights and, outside
  Docker, network access. A flaw in pandas or NumPy that allows code execution would be contained
  by the container, not by the process limits. For high-risk use, run workers on their own machine.
- The hash chain reveals changes to single records. Someone who can write to the database can
  recompute the whole chain. Export reports if you need evidence against the operator.
- Uploaded data is not encrypted by EMPIRICA at rest. Use disk encryption.
- Deleting data removes it from the application at once. The stored file follows within about 25
  hours, unless someone else uploaded an identical file. Existing backups keep it.
- There is no email: no address verification, no self-service password reset, no two-factor sign-in.
- An account is a single user. Projects cannot be shared, and there are no roles.
- Rate limiting covers sign-in and job counts, not every request. Put a limit in the proxy if the
  server is public.

## Review

Before the 1.0 release candidate, a separate agent that had not written the code reviewed it with
hostile inputs. It found no access across accounts, no code execution and no leaked secret, but 14
significant defects, among them an open redirect, unlimited request bodies and a race that could
block an investigation for good. All were fixed, each with a regression test
(`tests/server/test_review.py`, `web/tests/api.test.ts`). This was not a professional penetration
test.

## Checks

CI runs `pip-audit` and `npm audit` and fails on known vulnerabilities in shipped packages.
Security behaviour is covered by `tests/server/`.
