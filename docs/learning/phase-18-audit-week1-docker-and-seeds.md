# Phase 18 — Audit pivot, Week 1: the trace image, hostile output, seed variation, and two reviews

> **MODEL ANSWERS written by a sub-agent at Sri's request; Sri has not yet attempted these. Read, then self-test by covering the answer.**

Companion to the Week 1 Docker/seed quiz (2026-12-04). Format per `CLAUDE.md` §11: Concept → Where it appears → Interview answer → Common mistakes → Related questions. Questions 1–3 are about the new work; 4–5 are spaced repetition from phases 9 and 11.

---

## 1. Why a separate image, and what the minimal training image protects

**Concept.** A container image is an attack surface you ship. Everything installed in it is something a compromised process can use. So the question is not "can the sandbox image run a notebook?" but "who pays for the extra libraries?". Adding `ipykernel` and `nbclient` to the existing image would make every *server* training container carry a Jupyter kernel and its network-capable machinery, in exchange for a feature only the audit CLI uses.

**Where it appears.**
- `docs/decisions/017-trace-image.md`, lines 9–18: the two options, the decision (separate image), and the reasoning. The cost is stated honestly in line 18: a second image to build and keep pinned.
- `deploy/trace.Dockerfile` lines 15–24: the trace image adds `imbalanced-learn`, `nbclient`, `nbformat`, `ipykernel` and `psutil` on top of the sandbox image's pandas/numpy/scikit-learn/pydantic. Lines 8–10 say why in a comment.
- `deploy/trace.Dockerfile` lines 26–31: only `app/audit/trace` is copied. `api`, `application`, `infrastructure`, `agents`, `worker` and `security` are absent, so they cannot be imported.
- `deploy/sandbox.Dockerfile` (phase 9): installs only four packages, and its comment says the list "is a security control, not a size optimisation".

**What the minimal training image protects.** The server's training path runs experiments from validated `PlanSpec`s on CSVs the server parsed. That image has no database driver, no S3 client, no Docker SDK, and no kernel machinery. Even full code execution inside it has no client library to reach anything with, and the build fails if the runner imports something it should not (`RUN python -c "import app.sandbox.runner"`). Adding a Jupyter kernel there would add a message-passing server, a large dependency tree, and a place for the next library a user needs. That growth belongs in the image whose whole job is to run user code.

**Interview answer.** "The trace image runs code the user wrote, so it has to carry whatever their notebook imports, and that list only grows. The server's training image runs our own fixed executor and is deliberately four packages, because a compromised container with no database driver and no kernel has nothing to pivot with. If I merged them, every training run would inherit the surface of the audit tool. Two images cost me a second build and a second pinned dependency set, and that is a fair price for keeping the server path minimal."

**Common mistakes.**
- Answering "to save image size". Size is not the reason; the dependency list is a security control, as the sandbox Dockerfile says.
- Saying the separate image is *less* isolated. It uses the same run-time flags (ADR-017, Consequences). Only the contents differ.
- Forgetting the build-time import check (`trace.Dockerfile` line 49): it makes a missing import fail the build and not an audit.

**Related questions.** "What is in the trace image that is not in the sandbox image, and why does each item need to be there?" "Your CI builds the trace image but never runs a notebook in it; what does the build step still catch?" (An import the image lacks, via line 49.)

---

## 2. Treating `result.json` as hostile: three controls and one rule

**Concept.** The container ran code the user does not trust. Whatever it wrote to `/output` is therefore the attacker's output, even though our own `container_entry.py` is the one that nominally wrote it, because the hostile notebook shares the process tree and can overwrite or pre-create files in `/output`. The parent has to read it as untrusted input. Each control stops a different thing.

**Where it appears.** `src/app/audit/trace/docker_runner.py`.
- Lines 47–48: `_ContainerResult` is a Pydantic model with `ConfigDict(extra="forbid", strict=True)`.
- Line 30: `MAX_RESULT_BYTES = 2_000_000`, checked at lines 148–151 before the file is read. Line 31: `MAX_TRACE_BYTES = 100_000_000`, checked at line 75 before the trace is parsed.
- Lines 148–161: any `OSError`, `ValueError` or `ValidationError` becomes a *failed result*, never an exception that escapes and never a partially trusted one.
- Module docstring, line 11: "nothing is unpickled (ADR-015, Rule 1)".

**What each control stops.**
- **`extra="forbid"`** stops smuggled fields. Without it, a hostile result with `"cmd": "..."` or a nested payload would validate and ride along into whatever later code does `result.model_dump()` or splats it into a template. An unexpected key is evidence of tampering, not noise. (`tests/unit/test_docker_runner_parsing.py` pins this with a `"cmd": "rm -rf"` key.)
- **`strict=True`** stops type coercion. Lax Pydantic would accept `"ok": "yes"` or `"timed_out": 0` and quietly turn them into booleans, so a hostile or merely buggy result could claim success in a shape that only *looks* valid. Strict means the type is exactly what the schema says or the result is rejected.
- **`MAX_RESULT_BYTES`** stops resource exhaustion in the parent. A notebook that writes a multi-gigabyte `result.json` would otherwise be read fully into the CLI's memory by `read_text`. Checking `stat().st_size` first refuses it unread. The container's own memory limit protects the host from the container; this protects the parent from what the container leaves behind.

**Why nothing is unpickled.** `pickle.load` executes code chosen by whoever produced the bytes. The notebook is the producer. Loading anything it wrote with pickle in the parent would hand a hostile notebook remote code execution *outside* the sandbox, on the user's machine with the user's privileges, which defeats the entire reason `--docker` exists. ADR-015 Rule 1 therefore says the capture artifact is only ever unpickled inside a sandbox, and only JSON comes out. JSON can be malformed but it cannot run anything.

**Interview answer.** "Everything that comes out of the container is the output of code I don't trust, so the parent validates it like a request from the internet: a size cap before reading, a strict schema that forbids extra fields and refuses type coercion, and any failure becomes a failed audit instead of a crash. And the parent never calls `pickle.load`, because a pickle runs code when it loads, so a hostile notebook could escape the sandbox through the very file I used to bring results back. Only JSON crosses the boundary."

**Common mistakes.**
- "The container is isolated, so its output is safe." Isolation protects the host from the process, not the parent from the *data*.
- Using `extra="ignore"` (Pydantic's default) because "unknown fields are harmless". Ignoring means silently accepting what you did not specify.
- Validating after `json.loads(read_text())` but reading the whole file first. The size check has to come before the read.
- Thinking a read-only mount protects `/output`. It is the one writable mount (ADR-017), which is exactly why it is hostile.

**Related questions.** "What happens if `result.json` is missing because the container was OOM-killed?" (Lines 128–136: exit code 137 is reported as "ran out of memory" without reading the file.) "Why does `PipelineTrace` carry the `stdout` the container reported, and who caps it?" (`container_entry.py` truncates to `MAX_STDOUT_CHARS`.)

---

## 3. Why a generator splitter needs a different shift

**Concept.** A generator function does not run its body when you call it. It returns a generator object immediately, and the body runs later, one step per `next()`. Any "do X around the call" wrapper (set a value, call, restore the value) therefore sets and restores *before the body has done any work*.

**Where it appears.** `src/app/audit/trace/hooks.py`.
- `_shifted` (line 361): a context manager that sets `obj.random_state` to `seed + offset` and restores it on exit.
- `_shifted_iter` (lines 374–383): the generator wrapper. It loops, and for each step opens `_shifted(obj)`, calls `next(generator)` inside it, closes the context, and yields the item.
- `_seed_shifted` (lines 386–398): at line 394, `if inspect.isgeneratorfunction(original): return _shifted_iter(owner, original(*args, **kwargs))`. Otherwise it uses the plain `with _shifted(owner)` path.

**Why the naive version does nothing.** Take `KFold(shuffle=True, random_state=0).split(X)`. Calling `split` returns a generator at once. The shuffle happens inside the body, on the first `next()`, when sklearn calls `check_random_state(self.random_state)`. With a plain wrapper the sequence is: set `random_state = 1`, call `split` (returns a not-yet-started generator), restore `random_state = 0`, and *then* the caller iterates. The body now reads `0`. The shift was in force for zero lines of the splitter's code, and the stability rerun would report the same folds three times, with no error anywhere. (This is the case `test_a_generator_splitter_is_shifted_and_restored` in `tests/unit/test_seed_variation.py` pins.)

**What the generator wrapper does.** It keeps the shift active exactly while the body runs, one `next()` at a time, and restores `random_state` between steps. So the splitter sees `1` while it works and the user's object holds `0` whenever the user's own code looks at it. The test also asserts `cv.random_state` is `0` afterwards.

**Interview answer.** "A generator's body runs lazily, on iteration, not on the call. If I shift the seed around the call, I restore it before the splitter ever reads it, so the shift is a no-op and the stability rerun silently reruns identical folds. The fix is to wrap each `next()` so the shifted seed is live exactly while the body runs and put back in between."

**Common mistakes.**
- Testing only that the score changed for `train_test_split` (a plain function) and assuming splitters behave the same. The generator case is a different mechanism, and it fails silently.
- Leaving the shifted value on the user's object after the call. Then `print(cv.random_state)` in the user's notebook lies, and later cells see a different seed than they set.
- Shifting `random_state=None`. `_shift` only touches real `int`s and excludes `bool` (line 354 onward); `None` means "already nondeterministic" and is left alone.

**Related questions.** "Why is offset 0 pinned byte-identical to a plain run?" (It is the baseline; if offset 0 changed anything, the three runs would not be comparable.) "Why not patch `np.random.RandomState` globally?" (sklearn's own `isinstance(seed, np.random.RandomState)` checks would reject objects built before the patch.)

---

## 4. (Spaced repetition, phase 9) What each sandbox flag closes, and what loopback still allows

**Concept.** Each flag in ADR-005's list answers one specific attack. Learning them as a list is how they get forgotten; learning each as "if this flag were missing, then X" is how they get defended in an interview.

**Where it appears.** `src/app/sandbox/launcher.py`, the container-creation call: `network_mode="none"` (line 195), `read_only=True` (196), `user="65534:65534"` (200), `cap_drop=["ALL"]` (201), `security_opt=["no-new-privileges"]` (204), `tmpfs` for `/tmp` (210). The audit's `docker_runner.py` `_command` passes the same set as `docker run` flags. Context: `docs/learning/phase-09-sandbox-and-training.md` §2.

| Flag | The attack it closes | If it were missing |
|---|---|---|
| `--network=none` | Exfiltration and command-and-control | Code that got into the process could POST the dataset, or your credentials, to a server, or download a second stage. With no network namespace there is no route out. |
| `--read-only` rootfs | Persistence and tampering | Code could overwrite a system binary or a library the next run would load, or drop a payload. A read-only root means the only writable places are the tmpfs and the output mount. |
| `--cap-drop=ALL` | Privilege-requiring kernel operations | Default Docker capabilities include things like `NET_RAW` (raw sockets, packet forging) and `CHOWN`/`SETUID`. Dropping all of them removes the kernel features a post-exploit step typically needs. |
| `no-new-privileges` | Privilege escalation through setuid binaries | A process could execute a setuid-root binary or one with file capabilities and gain privileges its parent did not have. This flag makes the kernel ignore that elevation. The launcher's own comment: "the usual next step after a foothold". |

Related: `user="65534:65534"` runs as `nobody`, because uid 0 in a container is uid 0 to the kernel for anything that escapes a namespace.

**What loopback-only networking still allows.** `--network=none` gives the container only the loopback interface (`127.0.0.1`), with no route to anywhere else. That is exactly what the trace container needs: the Jupyter kernel and `nbclient` talk over ZeroMQ sockets bound to `127.0.0.1` inside the same container. So the kernel works, a notebook can open a socket to itself or to the kernel, and it can reach nothing outside. The test `test_the_container_has_no_network_and_cannot_write_input_or_root` shows the other side: connecting to `1.1.1.1:80` and a DNS lookup are both blocked.

**Interview answer.** "Network none stops exfiltration, a read-only root stops persistence, dropping all capabilities removes the kernel privileges a post-exploit step needs, and no-new-privileges stops escalation through setuid binaries. None of them is the whole defense. Together they mean a compromised process can neither phone home, nor write anything durable, nor climb. Loopback still exists under network none, which is all a Jupyter kernel needs, since its sockets are internal to the container."

**Common mistakes.**
- Saying "network none means no sockets at all". Loopback still works; that is why notebooks run.
- Treating the flags as redundant with each other. They close different holes, and ADR-005's phase-9 weakness note applies: the Docker socket the launcher uses is root-equivalent on the host (`threat-model.md` §95), so the flags protect the container, not the control plane.
- Forgetting that the trace image also writes to `/tmp`, so a tmpfs is needed (`trace.Dockerfile` lines 33–34), while the project's training runs do not need a kernel.

**Related questions.** "The container writes a result to a bind-mounted output directory. Which flag does that sit awkwardly with, and what is the compensating control?" (The writable `/output` mount is the one hole in the read-only story; the compensating control is that the parent treats it as hostile, §2 above.)

---

## 5. (Spaced repetition, phase 11) Why pairing folds by `fold_index` alone is wrong

**Concept.** A paired test compares the same *rows* under two conditions, so that row-to-row difficulty cancels out. "Fold 2 of A against fold 2 of B" is only a paired comparison if fold 2 holds the same rows in both. That is true only when both runs partitioned the data identically (same strategy, `n_splits`, `shuffle` and seed). If the splits differ, the matching index means nothing, and the test produces a number that *looks* paired and measures noise.

**Where it appears.**
- `src/app/domain/evidence.py` lines 462–476, `_same_split`: compares the two stored `validation_spec` documents, and returns `False` for an empty spec ("an unknown split is not a matching split").
- Lines 479 onward, `_paired_deltas`: "Keyed by `fold_index`, never by position", and its docstring says callers "must have checked `_same_split` first".
- `src/app/domain/skeptic.py` lines 188, 223 and 300: `payload.get("pairing") != "by_fold_index"` produces a `COMPARISON_NOT_PAIRED` warning ("a difference of means rather than a paired test and no significance test can run on it").

**The failure, concretely.** The candidate ran 3-fold CV and the baseline ran 5-fold. Both have a `fold_index` 0. Fold 0 of the 3-way split holds one third of the rows and fold 0 of the 5-way split holds a different fifth. Differencing them yields a delta, a mean, a t statistic and a p-value that all look legitimate. The p-value would be reported as evidence, and it compares unrelated test sets. Phase 11's fix was to make the stored split description the arbiter: equal `fold_index` means equal rows only if the specs agree.

**Why it matters for week 3.** The audit's interventions run repeated 5×5 CV with *paired seeds*: the original pipeline and each intervened pipeline must see the same 25 train/test partitions, so that the measured drop and its confidence interval (via `domain/significance.py`) cancel row difficulty. Two details carry over directly. First, the pairing key must now be `(repeat, fold)`, not `fold` alone, because five repeats each have a fold 0. Second, interventions that *change the split* are the dangerous ones. A group split or a time split by definition uses different partitions than the user's random split. Those cannot be compared fold by fold with the original run's folds; they are a different design, and the report has to say so or compare them by a different method (for example, against a corrected baseline evaluated on the same new split). Silently pairing them would be this same bug.

**Interview answer.** "A paired test is only valid if both arms scored the same rows, so fold 2 has to mean the same rows in both runs. If the split strategy, fold count or seed differ, `fold_index` is just a label and the pairing is fictitious, so I compare the stored split specs first and refuse to run the significance test if they disagree, reporting an unpaired difference of means instead. For the audit's repeated CV the key becomes repeat-and-fold with shared seeds, and any intervention that changes the split itself, like a group or time split, can't be paired against the original folds at all."

**Common mistakes.**
- Zipping two lists of the same length and calling it paired. Equal length is not equal rows.
- Pairing by `fold_index` across a 3-way and a 5-way split, or across two different shuffle seeds.
- Letting an *empty* spec count as a match. Unknown must mean "not paired".
- Applying a paired confidence interval to a group-split intervention in week 3 because the code path is the same.

**Related questions.** "What does the Skeptic report when the comparison is not paired?" (A `COMPARISON_NOT_PAIRED` warning, and no significance test.) "Why must `_same_split` be checked by the caller and not inside `_paired_deltas`?" (The function's contract is documented as trusting its caller; the check lives where the specs are in scope.)
