# prompts.md — session prompts for Evidence-Driven ML

Copy-paste prompts for working with Claude Code on this repo. `CLAUDE.md` is loaded automatically, so these stay short — they set the *mode*, not the rules.

Replace `<...>` placeholders.

---

## 0. First message of any session

```
Read CLAUDE.md and docs/00-scope-and-plan.md, then tell me:
1. where we are in the 12-week plan
2. what this session should build
3. any decision you need from me before you start

Do not write code yet.
```

Use this every time. It costs one message and stops the session drifting into the wrong week's work.

---

## 1. Start a build session

```
Session goal: <e.g. Phase 1 — FastAPI app, config, structured logging, Postgres + Alembic, health checks>

Follow CLAUDE.md §4. Before coding:
- what we're building and why it exists
- the realistic options and their trade-offs
- your recommendation, and what it costs
- anything you need me to decide

Then build it, with tests, and end with the §11 learning loop.
```

---

## 2. Ask for a decision brief (no code)

```
I need to decide: <the decision>

Give me a compact decision brief:
- the problem in 2 lines
- 2-3 realistic options
- honest trade-offs, including the downside of your recommendation
- what you recommend and why
- when we'd revisit this

Do not write code. Do not start until I answer.
```

---

## 3. Full deep-dive on a significant component

```
Component: <e.g. the job queue claim loop / the sandbox runner / refresh token rotation>

Use the full teaching format:
Problem / Intuition / Requirements / Options / Trade-offs / Decision /
Architecture / Implementation / Key patterns / Interview questions /
CS-core connections / Common mistakes

Reserve this depth for things that matter. Be concrete about this repo, not generic.
```

Use sparingly — the components listed in `CLAUDE.md` §4.1 as architecturally significant, and little else.

---

## 4. Write an ADR

```
Write docs/decisions/<NNN>-<slug>.md for: <decision>

Format: Context / Options / Decision / Why / Consequences / Revisit when.
Include the cost of the option you're recommending. If a real weakness exists
in the choice, say so in the ADR — a weakness written down is a strength in
an interview.
```

---

## 5. Code review of what was just built

```
Review what you just wrote as a senior engineer would, before I commit it.

Check specifically:
- domain/ purity (no framework imports)
- SOLID violations that will actually hurt, not theoretical ones
- error handling and failure paths
- security: authz, input validation, injection, resource limits
- missing tests
- anything over-engineered for our current requirements

Be blunt. List real problems only, ranked by severity. If it's fine, say it's fine.
```

---

## 6. Debugging

```
Failing: <test name or command>

<paste the full error>

Before changing anything: what is your hypothesis for the root cause, and
what would confirm it? Then fix the cause, not the symptom, and tell me
what the bug teaches about the design.
```

The last clause is the valuable one. Most bugs in this project will be teaching a real lesson about concurrency, ordering or isolation.

---

## 7. End-of-session quiz (if it doesn't happen automatically)

```
Run the CLAUDE.md §11 learning loop for this session.
5 questions: 3 from what we just built, 2 spaced-repetition from earlier phases.
Wait for my answers before grading.
```

---

## 8. Answer grading

```
Here are my answers:
1. <...>
2. <...>
3. <...>
4. <...>
5. <...>

Grade honestly. For anything I got wrong or thin, give the full answer with a
concrete example — a timeline, a code path, or a query. Then append the whole
exchange to docs/learning/.
```

---

## 9. Weekly review

```
End of week <N>.

1. What was planned vs what actually shipped?
2. Are we on track for the 12-week V1? If not, what gets cut — and cut scope,
   never quality or tests.
3. What's the biggest risk in the next two weeks?
4. Quiz me on 5 things from this week that I'd be asked in an interview.
```

Run this every Sunday. It's the thing that catches slippage while there's still time to react.

---

## 10. Mock interview

```
You are a senior engineer interviewing me for an AI Engineer role. I have
Evidence-Driven ML on my resume.

Ask me ONE question at a time about the system's design. Follow up on
weak answers the way a real interviewer would - "why not X?", "what
happens if that fails?", "how would you know?". Do not accept vague
answers or let me off the hook.

After 6 questions, tell me which answers would have passed and which
would have raised a flag.
```

Worth running at the end of each phase, not only at the end of the project.

---

## 11. When you disagree with Claude

```
I don't think <X> is right because <your reasoning>.

Push back if you think I'm wrong, and explain why. If I'm right, say so
and change it. Don't just agree with me because I pushed.
```

Use this often. Being able to argue a design point is exactly the skill the interview tests, and a model that folds the moment you object teaches you nothing.

---

## 12. Getting unstuck

```
I don't understand <concept> in the context of <where it appears in the repo>.

Explain it starting from what I already know, using our actual code as the
example. Then give me one question to check I've understood.
```

---

## Anti-patterns — don't send these

| Don't                                  | Why                                                                                                                |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| "Build the whole auth system"          | Too big. One session = one coherent component with tests.                                                          |
| "Just make it work"                    | Abandons goal 2 of the project. You'll ship code you can't defend.                                                 |
| "Add Kafka / Kubernetes / a vector DB" | `CLAUDE.md` §10. If you genuinely think one is needed, ask for a decision brief and let it argue you out of it. |
| "Skip the tests for now"               | They never get written.                                                                                            |
| "Write all of Phase 3–6"              | Nothing gets understood and everything needs rewriting.                                                            |
