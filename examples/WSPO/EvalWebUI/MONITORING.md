# WSPO Bench Monitor

Source: `/home/user/aikar-engine/examples/WSPO/EvalWebUI`. The WebUI lives inside WSPO; WSPO is next to the QLion training source directory `examples/qlora_training`.

Start the monitor from the repository root:

```sh
python3 "examples/WSPO/EvalWebUI/server.py" --host 0.0.0.0 --port 8765
```

The monitor listens on all host interfaces, as requested. Open http://192.168.0.22:8765 from the local network, or http://127.0.0.1:8765 on the host. This is a read-only monitoring service without authentication.

Runtime process details are saved in `examples/WSPO/EvalWebUI/background.json`; server output is saved in `examples/WSPO/EvalWebUI/server.log`.

## Source layout

- `server.py`: benchmark discovery, cached result parsing, GPU telemetry and HTTP API.
- `static/index.html`: monitor page and case-detail dialog.
- `static/style.css`: responsive vector cards and question cells.
- `static/app.js`: five-second refresh, per-vector grids, cell details and logs.
- `test_monitor.py`: result classification, stable grid positions and path validation tests.

## Data and display

Data is read from `/home/user/aikar-engine/experiments`, including the fixed 150-question recovery evaluation. The monitor does not change benchmark inputs, results or the evaluation runner.

Each vector has its own question grid. Vector cards wrap to the next line as screen width changes, without horizontal scrolling. Every vector uses the same question positions. Vector order follows the saved manifest and does not move when scores change.

Cell colors distinguish unmeasured, correct, incorrect, context overflow, generation limit, answer parsing failure and execution error. Click a measured cell to inspect the original question, generated answer and reasoning. Context overflow requires an explicit error record; absent files remain unmeasured. The current evaluator aborts on request-level errors without saving a per-question error record, so those cases cannot be inferred from missing files.

Partial accuracy uses completed cases. The best score is selected only from fully completed vectors. ETA excludes reused results when estimating the current vector's processing speed; it is an estimate, not a deadline.

## Validation

```sh
python3 -m unittest discover -s "examples/WSPO/EvalWebUI" -p 'test_*.py' -v
node --check "examples/WSPO/EvalWebUI/static/app.js"
```

## Reasoning answer recovery

When final-answer parsing fails, the scorer looks for explicit answer statements in the saved reasoning. Supported forms include `The answer is 2.`, `Final answer: B.`, `Final decision: 2.` and `정답은 2.`. A period is required. Only the last complete matching statement is considered; an invalid last statement does not allow an earlier answer to be selected. Successful final-answer parses are never overridden.

Recovered answers contribute to the score. Recovered correct cells use green stripes; recovered incorrect cells use red stripes. The detail dialog shows the exact matched statement. Original scores remain in `original_score`; the generated response and reasoning are unchanged. Generation-length failures with unparseable final content may recover if the reasoning contains a complete explicit answer.

`rescore.py` applies this rule to completed response files and refreshes completed-vector summaries and rankings. Its watcher checks new results every ten seconds without restarting inference and exits after the benchmark completes. Watcher state is recorded in `rescore-background.json` in the evaluation directory, and recovery totals are recorded in `rescore-status.json`.

## Thinking genre-rule rejection

The quality policy checks the entire thinking trace, independently of the final answer. Explicit genre-based culprit-selection rules, such as `In mystery logic: Perfect Citizen = Often a Red Herring. Person with specific tools and a suspicious smile = The Culprit.`, invalidate a response even when its answer label matches. The first matching statement and its character offsets are saved in `quality_rejection`, and the previous score is saved in `before_quality_review`. These cells have a separate red cross-stripe display.

This rule takes precedence over reasoning-answer recovery. For example, recovered question 97 also contains explicit genre rules and therefore is not accepted as a positive under the current policy. Detection uses explicit English/Korean genre-rule patterns in `cliche_policy.py`; it does not claim to detect every possible semantic paraphrase.

The current curated training data is installed in `runs/musr-heretic/curated` under WSP-framework. Historical rollout files and existing vectors remain unchanged. `quality-overrides.json` changes the training class of flagged original rollouts; `curation-extra-negative.jsonl` adds rejected evaluation traces and withdrawn supplemental positives. The runner reads these inputs for subsequent vector generation. Curated source output and the audit counts are in `experiments/musr-data-curation-20261123`.

## Scoring policy v2

The policy is defined by sentence structure and evidence categories rather than exact example strings. On final-answer parse failure, a positive assessment of one option (`is`/`looks` with a professional, logical, solid, coherent, sound or related assessment) is another supported answer statement. The final complete period-terminated statement wins across explicit-answer and option-assessment formats. Negated, conditional, quoted-example and conflicting multi-option assessments are excluded. The recovered index still must match the reference answer to score a correct response.

Genre wording alone does not invalidate evidence aggregation. Sentence-level exceptions cover multiple evidence factors such as motive, means and opportunity, a summary referring to previously listed evidence, victim-related motive, belief-state reasoning, consistency checks and role allocation. An exception does not whitelist other shortcut sentences in the same thinking trace. Archetype equations, suspicious-smile shortcuts and keyword-as-culprit rules remain rejected.

`scoring.py` restores the original strict score before reapplying both policies, so earlier false rejections can be reversed. Original generated text is not edited. `audit_policy.py` saves before/after changes and exact evidence spans to `experiments/musr-data-curation-20261123/policy-v2-audit.json`. Regression tests include variants and counterexamples; these checks do not establish that all possible natural-language paraphrases are covered.

With `--sync-curation`, the score watcher rebuilds and validates the curated training pool when another vector completes. `install_curation.py` validates recovered/restored positives before updating the runner inputs. Recovery correctness and quality review are both required for positive inclusion.

## Psychological disclosure exception (quality policy v3)

A statement about a culprit slipping up in speech, inadvertently disclosing a detail, a verbal error, or a slip of the tongue is treated as psychological/information-disclosure reasoning. Detection combines a speech-error or unintended-disclosure structure with information/statement vocabulary, rather than matching one example sentence. The detail view labels this `psychological_disclosure_reasoning`.

The exception remains local to a statement. Physical slipping, suspicious-smile stereotypes, archetype equations, and unrelated shortcut claims elsewhere in the same trace are not exempted. Original strict scoring still determines whether an accepted answer is actually correct.

## Ambiguous psychological indicators (quality policy v4)

General statements about agitation, silence, evasiveness or dialogue-based psychological tells are marked `quality_review_needed` when they do not make an unconditional guilt claim. They are not automatically classified as genre shortcuts; original answer correctness and class are preserved. The grid uses an amber outline, and case details show the exact statement requiring review. A separate unambiguous shortcut in the trace can still cause rejection.

Vector 27, question 159 is a review-flagged ordinary incorrect response: the model chose option 1 while the reference answer is option 2. Removing the false genre-rejection flag does not make its answer correct.

## Review-needed category resolved as rejection (quality policy v5)

The previous ambiguous psychological-indicator review category is now a cliche rejection, per user instruction. These responses score incorrect and are classified as negative; `quality_rejection.rule` is `psychological_generalization_shortcut`. The earlier v4 review-only behavior is superseded. Specific verbal slips, involuntary information disclosure, consistency reasoning and evidence-aggregation exceptions remain available. The monitor no longer lists a review-needed legend entry.

## Context-based algorithm (quality policy v6)

No question/vector allowlists are used. Generic psychological statements can be exempted when later reasoning contains a concrete person-level, trigger-linked reaction and an interpretation connecting the reaction to the case. Hypothetical reactions and non-person physical events do not qualify. Supporting sentence spans are stored with the exemption and shown in case details. Without those supporting observations, the prior rejection policy remains in force.

A disjunction between hiddenness and a victim-related motive is exempted only when later reasoning supplies an actual victim-related conflict and the conclusion uses that conflict rather than hiddenness as its basis. Merely mentioning a possible conflict does not suffice. Category-level genre hierarchies that rank one type of motive above another remain rejected independently of any earlier exemption.

These are structural language heuristics, not a proof of factual validity or complete natural-language understanding. Tests cover supported forms, branch-selection counterexamples, negation and hypothetical evidence. `audit_policy.py` checks repeated scoring and verifies that every recorded claim and supporting span exactly matches the original thinking trace.

## Scheduled vector rebuild after all evaluations

`post_eval_rebuild.py` is running as a detached completion-triggered job. Its plan, status and logs are in `experiments/musr-post-eval-rebuild-20261123`. It waits for all 17 selected vectors and all 150 fixed cases per vector, verifies the evaluator has exited, and waits for the score watcher to finish.

The job then re-scores using the latest policy files, rebuilds the curated cumulative pool, and adds every one of the 2,550 evaluation responses. Exact training-text duplicates are removed; inconsistent scores for identical text block the build. Balanced positive/negative generator inputs are frozen with hashes. Changes to the policy during finalization cause re-scoring before generation.

When both V100 GPUs are free, the job uses the existing chunked mean-vector generator configuration. Output is written to a pending file, then checked for valid GGUF structure, expected tensor names/shapes/types, finite values and a nonzero vector before becoming `runs/musr-heretic/post-eval-20261123/control_vector.gguf` under WSP-framework. Previous vectors are preserved. The job records the final ranking, input manifests, command, vector hash and completion status.

The WebUI shows the queued/rebuild phase above the vector grids. Failed or incomplete evaluations cannot trigger vector generation. This is a background process dependent on the host staying up, not a wall-clock or reboot-persistent schedule.

## General task-knowledge exceptions (quality policy v7)

The genre-shortcut filter accepts five structural kinds of knowledge reasoning without matching exact quoted examples: pairing people to complement capability gaps; refraining from attributing knowledge of an unobserved action; using an initially known location as the prior state; basing an answer on a character's knowledge, beliefs or perception; and choosing a more specific location that is known to the character.

Knowledge qualifiers are required. A mere first/last mention does not receive the known-location exception, and a general reference to knowledge cannot excuse a claim that ignores later observations. Exceptions remain sentence-local and do not waive unrelated culprit stereotypes elsewhere in a trace. The rule does not force an answer to be correct: normal reference-answer comparison remains in effect.

Current and completed evaluation results are re-scored and the curated training data is updated. The queued post-evaluation rebuild loads the latest policy files after evaluation completes, so this revision is included automatically.


## Source grounding and permissive default (quality policy v8)

This revision supersedes the broad genre-generalization rejection rule above. Genre wording alone is allowed. The filter targets detected unsupported selection rules: archetype equations, motive-category hierarchies, unsupported behavioral guilt rules, keyword/mention-order shortcuts, and unsupported weapon-priority or false-belief template claims. Ordinary knowledge, observation, role allocation and other reasoning remain allowed; matching the reference answer is still required.

Weapon-priority claims require a concrete weapon and relation (possession, use/access or physical traces) in both the original problem and the reasoning. Korean/English concept patterns match the same weapon and relation category. Negated, speculative, unrelated-weapon and unsupported exclusive-access claims do not supply support. Explicit Latin actor names must be compatible when present in both spans. A false-belief template claim requires an actual source update, a missed-observation event and a reasoning inference about the resulting knowledge state. A template name alone does not qualify. Original question text, not reference answer labels, supplies the evidence; all evaluation, curation and final rebuild paths use it.

The UI records original-source and reasoning evidence separately. Tests include true/unsupported pairs, contradictory and hypothetical evidence, actor and weapon mismatches, and the permitted knowledge examples. These are bounded structural checks, not a semantic truth oracle: Korean-to-English actor alignment, paraphrases, event ordering and relations beyond the implemented patterns can still be missed or misclassified. Unrecognized ordinary statements are allowed, rather than automatically treated as hallucinations.


## Quoted tool-use dialogue (quality policy v9)

A tool named in a quoted question can be resolved into the immediately following quoted answer when the answer affirms past use or handling. The parser requires adjacent dialogue turns with a bounded attribution gap and no suspect/topic switch. A pronoun or omitted repeated noun can refer to the question's tool. It saves the exact question-through-answer source span, then matches the reasoning's concrete weapon/use relation. Cutter/cutting-machine terms are included in the bilingual weapon categories, and Korean death descriptions identify the murder weapon.

A question alone is not a confirmed fact. Denial, speculative use, hypothetical use, merely watching, explicit use of another tool, a different murder weapon, and distant or switched-topic answers do not qualify. Deictic genre frames such as `In many of these` are routed through the same grounding check instead of bypassing the filter. No vector/question IDs or exact example sentences are used in the policy.


Source tool-use support is limited to the claim being evaluated. It does not validate unrelated weapon-linked claims about evidence concealment, failure to mention a tool, or a calm/prepared-person stereotype just because the problem happens to establish tool experience. Regression tests cover these cases separately from the permitted access/knowledge inference.


## Direct evidence criteria (quality policy v10)

Direct or explicit links to the murder weapon and established falsehoods are permitted evidence-selection criteria, including a disjunction between those criteria. This includes comparing which link is most direct. The rule matches relation types and exposed/proven lying, rather than entire example sentences or sample IDs. These general criteria do not need to repeat concrete source evidence in the same sentence. Reference-answer comparison still determines correctness.

The sentence-local exception does not waive stereotype shortcuts, unsupported calm/prepared-person claims, negated evidence, dismissal of facts, or categorical proof claims. An accepted evidence criterion does not exempt unrelated sentences elsewhere in the trace. Existing source-grounding rules continue to apply to other weapon-priority assertions.

## Current-vector boundary and priority measurement

`priority_rebuild.py` replaces the earlier wait-for-all-17 schedule. Its detached controller waits for the current vector's summary, pauses the evaluator at that boundary, stops its model server and the score watcher, and preserves the original evaluation as paused. A complete-prefix snapshot validates every expected response and retains exactly the same 150 cases. The full original plan is preserved in `original-full-plan.json` under the existing job directory.

The existing rebuild pipeline then re-scores and curates, combines the cumulative data with all responses in that completed prefix, freezes inputs, generates and validates the new vector. The controller evaluates that vector before any remaining original vector, using the unchanged fixed cases, seeds, temperature 1.0, token limit and 12-worker evaluator. Results appear in `experiments/musr-priority-vector-20261123`; UI vector number 64 identifies this new artifact and does not create a production round-0064. Original unevaluated vectors remain paused after priority measurement. The final result is re-scored using the latest policy.

The controller plan is `experiments/musr-post-eval-rebuild-20261123/priority-plan.json`, with logs in `priority-controller.log`, `priority-build.log` and `priority-scoring.log`. The model/evaluator are stopped only after the current vector's summary exists. An incomplete or mismatched response blocks snapshot creation. Boundary polling and process identity checks protect the running requests; if a subsequent server starts during the boundary transition, it is stopped before priority generation.

## Exact duplicate requirement

Duplicate removal requires byte-identical UTF-8 reasoning and final response text. Do not trim whitespace, normalize line endings or Unicode, compare by meaning, or deduplicate by question ID. The existing fingerprint includes the unmodified rendered prompt, reasoning and response, which is stricter than comparing the two completion fields alone. Distinct reasoning or response bytes must remain separate records.

The active generation inputs were audited against all 1,962 source records with a multiset of exact reasoning/response byte tuples. All 101 collapsed duplicates passed, and the frozen input hashes were unchanged. The report is `experiments/musr-post-eval-rebuild-20261123/byte-exact-dedup-audit.json`.


## Combined concrete behavior (quality policy v11)

An evidence combination with at least two distinct motive/means/opportunity categories can include a suspicious-behavior label when it describes a concrete action involving an object, such as concealing an item or discarding a container. The label alone does not trigger rejection. Smile/archetype shortcuts, generic agitation/silence, fact dismissal and categorical proof assertions do not receive this exception. This is a sentence-local evidence criterion; reference-answer correctness and other quality findings still apply.

## Filtered and unfiltered accuracy

Each vector card shows both quality-filtered and unfiltered accuracy with the same measured-response denominator. Unfiltered correctness is taken from `before_quality_review.correct` (after answer recovery), not `original_score.correct` (before recovery). Rejection counts include all rejected traces; a separate count reports how many were correct before rejection. Rejected cell IDs are available in the API and the card count tooltip. Green-striped rejected cells were correct before filtering, red-striped rejected cells were already incorrect. Case details show both verdicts. Summary JSON records `unfiltered_correct`, `unfiltered_accuracy` and `quality_rejected_correct` alongside existing filtered fields. This display does not change training labels.


## Technical evidence and calculated behavior (quality policy v12)

Specific technical/professional links to the murder weapon and behavior patterns suggesting planning, calculation or premeditation are permitted evidence criteria. They can be combined as alternatives. The rule matches the relation category, rather than the exact example sentence, and remains sentence-local. Existing stereotype, dismissal, negation and categorical-proof guards still apply. Both dashboard accuracy measures use the same answer-recovery result; only filtered accuracy applies quality exclusions.


## Weapon proficiency, access and related activity (quality policy v13)

Weapon proficiency, practical familiarity, ready access and actually performing a weapon-related activity are permitted evidence criteria. The exception includes generic comparisons of the person most proficient with the weapon or having easy access. Matches use capability and activity relation categories, not full example strings or question IDs. Sentence-local stereotype, dismissal and categorical-proof guards still apply; the reference-answer check remains unchanged.


## Explicit bilingual final-decision names (answer recovery v3)

`Final decision: Name.` already belongs to the period-terminated declaration grammar, including Markdown around the heading or name. A name matching a choice directly is accepted. When Latin-script names differ from Korean choices, the parser can use explicit `Latin-name (Korean-name)` or reverse parenthetical mappings in the same reasoning trace. The Korean name must match a choice and the candidate must resolve to exactly one choice. It does not guess transliterations or use the reference label to resolve a name. Conflicting mappings, missing mappings, a missing final period and an invalid later declaration remain unrecoverable. The last complete declaration still wins, and successful final parses are preserved.


## Prebuilt name lookup and named-number declarations (answer recovery v4)

`name_aliases.json` contains precomputed Korean-name/Latin-name aliases for murder-question choices from the full dataset and evaluation manifests. `build_name_aliases.py` uses Hangul syllable decomposition with common syllable spelling variants and compatible bilingual declarations from stored reasoning. It reads no answer labels or predictions. The parser folds case and name separators for lookup only; stored reasoning/response bytes and duplicate matching are unchanged. The current trace's explicit bilingual declarations take priority; otherwise the lookup must select exactly one current choice. General words and locations are excluded from the name table. The table is included in subsequent vector-build policy hashes.

`Final Answer selection: Name (2).` is a supported period-terminated declaration. Its explicit choice label determines the answer when valid, but a name that clearly resolves to a different choice invalidates recovery. Missing periods, out-of-range labels and invalid later declarations remain excluded. The last completed declaration still wins and successful final parsing is preserved.

## Specific weapon connection (quality policy v14)

A specific or concrete connection to the murder weapon is accepted in the same evidence-criterion family as direct and explicit connections. This is a relation-pattern rule, not a full-sentence or question-ID exception. Separate unsupported statements elsewhere in the trace can still trigger filtering. Filtered and unfiltered dashboard accuracy retain separate values.


## Weapon as a general clue (quality policy v15)

General statements that a weapon can point to, indicate or implicate a perpetrator are accepted evidence criteria, without requiring a more specific weapon-priority assertion. This is a relation-pattern rule. Keyword matching, archetype shortcuts and unrelated invalid statements retain their separate checks.


## Location aliases and conclusion statements (answer recovery v5)

The prebuilt alias table now also contains location noun phrases paired explicitly with actual Korean object-location choices in stored reasoning. Allowed phrases consist of location nouns and bounded location modifiers; narrative clauses, object-movement statements and generic evaluations are excluded. Quoted Korean/English parenthetical pairs in the current trace can resolve location names too. For example, `Cubicle` can resolve to an explicitly paired Korean cubicle choice. A double-check/re-examination statement alone supplies an alias, not an answer declaration.

`Option 3 (choice text) matches my conclusion.` and equivalent conclusion-agreement statements are supported period-terminated declarations. A description that maps to a different option invalidates recovery. For `object_placements` only, `Therefore, Name will look in the bag.` and a first-place-to-look declaration can specify an answer location. These forms share last-complete-declaration precedence with explicit final answers. Conditional/example prefixes, missing periods and ambiguous locations are excluded. The displayed unfiltered score still includes these answer recoveries, before applying quality rejection.


## Tool background and context-dependent interview claims (quality policy v16)

A tool linked to a specific character's textual background is an allowed evidence criterion. A claim that merely mentioning a murder weapon or its mechanics identifies the culprit is not blanket-allowed. It requires actual source-grounded tool handling, learning or project experience that the reasoning uses; the supporting source/reasoning spans are retained. Negated mention rules and categorical proof claims do not receive this exception. No review-needed category is added.

A corpse being found by a weapon does not establish a suspect's tool access or physical traces. Discovery sentences that describe the death are excluded from that evidence category unless they include actual fingerprint/blood/DNA traces. Curation now preserves the latest rejected-evaluation sources in its restoration history before rebuilding classes, so newly allowed correct traces can move back to positive across successive policy revisions.


## Source-grounded contradiction-or-link criterion (quality policy v17)

The general contradiction-or-direct-case/weapon-link criterion is allowed when the trace and original problem supply a real weapon handling/skill/access link, or the source contains an explicit same-proposition polarity contradiction used by a contradiction statement. The latter bounded check covers matching English propositions with opposing `not`/`never` polarity and does not infer arbitrary semantic contradictions. The first supporting spans are retained; an unsupported template statement alone does not qualify.

Nail-gun terms and explicit tool skill are recognized. The phrase `not unusual` (and corresponding Korean wording) does not negate an otherwise affirmative ability statement. A separate denial of tool use still counts as a negation. No sample/vector exceptions are used.


## Comparative option verdicts and final-check headings (answer recovery v6)

`Option 2 is the more logical choice.` already matches the affirmative option-assessment grammar and is covered explicitly by regression tests. `Final Check/Review/Verification of Option 2:` is now detected and saved in `reasoning_answer_checks`, including on successfully parsed responses. A heading alone is not an answer declaration and does not override a valid final answer. When a later heading names the same option as the selected prior complete declaration, its source span is linked as `reasoning_fallback.check_heading`. A later completed answer declaration still wins. Case details show detected headings and distinguish confirmations from uncommitted review subjects. No final period is required for detecting a heading; scored answer declarations retain their period requirement.

## Live priority-evaluation rescoring

The priority evaluation now has a detached `rescore.py --watch` process recorded in its `rescore-background.json`. It re-scores new responses every 10 seconds, so supported reasoning declarations do not remain shown as parse failures until the final sweep. It exits after observing completion twice. No inference requests are interrupted.

Scorer initialization and updates use a per-run `rescore.lock` with an exclusive file lock, so a live watcher and final one-shot scoring cannot collide on temporary output files. The watcher checks hashes of the scorer, both policies, source-grounding helper and alias table, then re-executes itself when these change. Case 64/600 was verified as recovered from `Final decision: Option 2.` with the matching reference answer. Concurrent live/final scoring is covered by an integration test.


## Last-review candidates and balanced-option verdicts (answer recovery v7)

Per user instruction, a period-terminated `Let me look at Option 1 one last time.` or equivalent final-review phrase can recover an option as `last_review_candidate`. This is a supplementary inference, not an explicit choice declaration, and the detail view labels it accordingly. Conditional/example/quoted forms and out-of-range options remain excluded. Later completed declarations and affirmative option verdicts win by the same position ordering. A favorable `balanced` option verdict is now supported; a later `Option 3 is the most balanced.` supersedes an earlier review of Option 1. Strictly parsed final answers remain unchanged.


## Affirmative option requirements (answer recovery v8)

Period-terminated `Option 3 satisfies ...` statements and equivalent meets/fulfills/conforms-to requirement statements can recover an option as `option_requirements`. Negation, partial-only fulfillment, exceptions/violations, conditional/example prefixes, conflicting multi-option comparisons and missing periods are excluded. Optional choice text must not resolve to a different option. Later declarations still take precedence. This affects answer recovery only; reference comparison and quality filtering remain separate.


The priority vector-64 evaluation is also a curation source. Recovered correct traces enter supplemental positive data, while quality-rejected traces that would otherwise be correct enter supplemental negative data. Identical prompt/reasoning/response text is deduplicated with the existing exact-byte criterion. This prepares subsequent vector inputs; an already generated vector is not rewritten.


## Latest review determines recovery (answer recovery v9)

Per the latest user instruction, a final-check/review heading now counts as a candidate for scoring even when it has no subsequent affirmative verdict. It supersedes earlier answer declarations when it occurs later. A later answer declaration or review candidate supersedes it in turn. This replaces the earlier heading-only metadata behavior of v6. Colon-terminated review headings are explicitly allowed without a final period. Conditional, example, quoted and invalid-label headings do not recover an answer; strictly parsed final responses remain unchanged. The recovery kind `final_check_candidate` and UI detail identify scoring from the final review target.

## Two remaining candidates, rebuild, then vector 65

The detached `top2_rebuild.py` pipeline is configured in `experiments/musr-top2-rebuild-20261124/pipeline-plan.json`. It evaluates only vectors 19 and 43 in `musr-top2-20261124`, selected from the remaining candidates by the latest filtered 12-case validation score and then completion-token count. All original unselected vectors remain paused. The same fixed 150 cases, seeds, temperature 1.0, scale 1.0, token limit and 12 concurrent requests are preserved.

After those two evaluations, it merges the seven completed original 150-case vectors, vector 64 and the two candidates into a validated ten-vector snapshot. The existing rebuild pipeline re-scores all sources with the latest policies, refreshes curation, deduplicates only identical training texts, freezes/hash-checks inputs and generates/validates a new vector in WSP `post-top2-20261124`. The optimized generator template used for vector 64 is reused. Vector 65 is then evaluated on the same 150 cases in `musr-rebuilt65-20261124` and scored again. Both stages have live scorers with policy auto-reload and per-run locks. Final recovered positives and quality-rejected negatives enter cumulative curation for subsequent builds.

The WebUI includes both new evaluation runs and their shared pipeline status. Completion and input-integrity guards prevent generation from incomplete or changed cases. Source vector hashes are checked; historical vectors and evaluation files are preserved.


## Means as a decisive clue (quality policy v18)

Generic statements that the means or weapon is a smoking gun, decisive clue or key evidence are accepted evidence criteria. They do not require a source-grounding exception merely for this general criterion. Existing keyword/archetype checks remain sentence-local and can reject separate unsupported statements. Live scoring auto-reloads this policy; candidate inference continues uninterrupted and the queued rebuild freezes the latest policy after evaluations finish.

## Investigation-linked motive comparison (quality policy v19)

A debt-versus-silencing comparison can be exempted when both the original problem and the reasoning connect investigation/exposure of wrongdoing to a suspect's company, boss or other concrete interest. The policy stores the exact source and reasoning evidence spans. It does not exempt a debt-red-herring claim without source support, a denied investigation or a hypothetical invented conflict. The investigation event itself is checked for negation; unrelated wording such as a detective not forgetting the investigation does not negate it. Other unsupported shortcuts elsewhere remain independently checked.


## Specified tool reference (quality policy v20)

A reference to the person associated with the specific tool mentioned in the problem is an accepted evidence criterion. The rule treats mentioned/named/stated as identifying the tool, not as a shortcut based on mention order. First/last-mentioned selection and separate smile/archetype shortcuts do not receive this exception. The current candidate evaluations and queued rebuild load the latest version automatically.


## Confidence, standing conclusions and modal location search (answer recovery v10)

Confidence declarations (`I am confident it is ...`) and standing/remained conclusions are supported period-terminated answers. Existing local bilingual declarations and the prebuilt alias table resolve names. Object-location questions additionally support conclusion-marked `would look/search/check ... in/at/inside/on LOCATION` statements with bounded intervening text. A conditional describing the act of searching (`if he were to search for the card`) is accepted; conditional new observations, examples, route negation and absent periods are excluded. These location rules remain limited to object-placement tasks and share the same last-declaration/review ordering.

## Subject-routing experiment after vector 65

This experiment is isolated under `experiments/musr-subject-experiment-20261124`, with its plan in `experiment-plan.json`. It waits for the complete vector-65 pipeline, then ranks every completed fixed-150 vector separately for murder, object placement and team allocation. Grading uses only recovered/parsed option correctness. Reasoning-quality rejection is not applied. Ties use the subject's completion-token total. Original results and model files are preserved; answer-only baseline copies appear in `musr-subject-baselines-20261124`.

The selected vector's actual generator command, positive/negative TXT and matching JSONL records supply its seed corpus. Every input line must be reconstructed exactly, and source vector/input hashes are checked. Immutable assisted-positive records are used only when they actually match an original input line. All seed subjects are preserved because an early winner can have been trained on a different subject. Current records belonging to the target subject are added, all are regraded, and ungradable records are excluded from both classes. Exact UTF-8 prompt/reasoning/response duplicates are merged. Known wrong answers remain negative. The canonical three MuSR partitions are validated against the fixed-case metadata; the generic normalizer's dataset-level `musr` tag is not used as a subject.

Each subject has frozen positive/negative JSONL and generator TXT files, an excluded-record ledger, source provenance, class counts and hashes. Recovery-policy changes before or during preparation/generation cause a new isolated attempt. The existing optimized mean generator and four-layer configuration are reused. Artifact directories are under WSP `runs/musr-heretic/experiments/subject-routing-20261124`; vectors 66, 67 and 68 are display IDs for the experiment, not production rounds.

The experiment evaluates each vector only on its own fixed cases, retaining original seeds, temperature 1.0, scale 1.0, token limit and 12 workers. There are 60 murder, 48 object and 42 team cases, totaling 150, not 450. The UI marks other-subject cells as not applicable and displays answer-only scoring, ungradable counts and the final routed aggregate. Ungradable benchmark answers remain failures in the fixed denominator; only training excludes them.

`comparison.json` and `RESULTS.md` report the routed total and each subject versus both vector 65 and the prior task-winner combination, with token totals and gained/lost cases. Selection and training overlap the same fixed-150 set, so this measures in-sample change, not held-out generalization. No claim of improvement is made before the experiment finishes. The canonical cumulative curation is not replaced by experimental inputs.

2026-11-25: `musr-combined-best-20261125` applies vectors 27, 51, and 5 together via `--control-vector` at scale 1.0 each. It evaluates the same fixed 150 cases with answer-only grading, temperature 1.0, seeds `42 + task_index`, and 12 parallel requests. Display ID 69 identifies this combination, not a newly generated vector.

2026-11-25: `musr-combined-comparison-20261125` waits for combination 69, then evaluates 70 (66+67+68, scale 1 each), 71 (27+51+5, scale 2 each), and 72 (66+67+68, scale 2 each). Each uses all fixed 150 cases with identical answer-only scoring and sampling settings. `comparison.json` ranks all four combinations after completion.

Continuation update: combinations 69-72 now require completed responses. An 8192-token cutoff is continued from its saved prefix, up to 16384 total generated tokens. Legacy chat outputs retain their exact stored reasoning/content text; original token IDs and RNG state were not saved, so bit-exact continuation is unavailable. New outputs preserve token IDs and resume without retokenizing the generated prefix. Every first-stage checkpoint is saved; responses still limited at 16384 stay ungradable. The queue repairs 69 before running 70-72. Continuation server: 8 slots, 24576 context per slot, context shifting disabled, same seed/temperature/vector scales. Original files are archived under each vector directory in `original-8192`.

Repeated native continuation server exits were confirmed as SIGSEGV on 2026-11-25. The runner now saves all first-stage responses, stops that server, and uses a fresh server for the continuation stage. Prompt RAM caching and idle-slot cache snapshots are disabled. A saved 8192-token prefix passed two consecutive 64-token continuation requests in the diagnostic server; this is a smoke check, not proof of long-run stability. Check `diagnostic/result.json` and `server-exit.json`. Completed responses and partial token checkpoints are reused after failures.

`musr-current-only-add72-20261125`: train delta vector 73 exclusively on final responses from combinations 69-72 (600 source records: 212 Positive, 382 Negative, 6 ungradable excluded; no exact-byte duplicates). No old training completions are included. Original prompt templates are reused only to render the same questions. Evaluate combination 74: vectors 66/67/68 at 2.0 each, plus delta 73 at 1.0. Same fixed 150 questions, temperature 1.0, original per-question seeds, 8 parallel slots, and 16384 total generated tokens with two-phase continuation. The generator context is 24576 to fit the longer completed responses. Training/evaluation overlap; this experiment does not establish held-out performance.

`musr-scale-sweep-20261125` waits for the vector 74 experiment controller to finish. It evaluates IDs 75/76/77 for base combination 69 (27+51+5) at per-component scales 2.5/1.5/0.5, then IDs 78/79/80 for base combination 70 (66+67+68) at the same scales. No delta 73 is included. All six use the fixed 150 cases, answer-only completion-required scoring, original seeds, temperature 1.0, 8 parallel slots and two-phase continuation up to 16384 generated tokens.

`musr-focus78-20261126`: original 79/80 sweep is paused at user request. Reference 78 is 66+67+68 at 2.5 each, 62/150. IDs 81/82/83/84/85 evaluate common component scales 2.6/2.4/2.75/2.25/3.0 in that order. References 72 (2.0, 58/150) and 78 are included in the final comparison without rerunning them. Fixed 150 cases, original seeds, temperature 1.0, 8 parallel, two-phase continuation up to 16384; unfinished samples remain ungradable.

Focus sweep recovery update: `musr-focus78.service` is a transient systemd user service with `Restart=on-failure`, no start-rate limit and a 10-second restart delay. The focus controller retries evaluation failures without a fixed attempt limit and replaces its worker process group after 600 seconds with no token heartbeat, checkpoint, or server-log progress. Native completions use SSE with a 300-second socket inactivity timeout instead of the old 900-second whole-response wait; partial token prefixes are saved on transport interruptions. The WebUI displays automatic recovery. Status: `systemctl --user status musr-focus78.service`; explicitly stop this job with `systemctl --user stop musr-focus78.service`. The earlier scale sweep remains paused.

`musr-subject-mixed-scales-20261126`: waits for the focus78 service to finish, then selects the best completed common-scale candidate per subject and per vector family. Correct count is primary; ties use generated token consumption within that subject. Candidate 86 mixes 27/51/5 at their murder/object/team winning scales; candidate 87 mixes 66/67/68 similarly. All three weighted vectors apply to every question. Selection remains provisional while queued and freezes immediately before evaluation. It is an observational heuristic because prior sweeps varied all component scales together. Same fixed 150, seed, temperature, 8 parallel, 16384 total and streamed checkpoint recovery. User service: `musr-subject-mixed-scales.service`.

Mixed-scale experiment also includes candidate 88, the additive combination of all six components from 86 and 87 at their individually selected scales, without renormalizing. It runs after 86 and 87 on the same fixed 150 cases. Final scales are recomputed at the end of the focus sweep before freezing all three candidates together.

User priority update: focus sweep was explicitly paused during candidate 83. Its saved responses remain intact; incomplete 83 results are excluded from scale selection. Mixed candidates 86-88 were frozen using completed summaries and now run first. The focus service remains stopped until resumed.

Direct-generation update for priority mixed combinations 86-88: new requests now use n_predict=16384 from their first token, within the unchanged 24576-token context. No normal 8192-token cut/restart is scheduled for new responses. Already saved 8192-token cutoffs are continued to the same total cap, and streamed transport interruptions still preserve prefixes. Saved completed responses are retained.

`musr-refine88-20261126` evaluates three modifications of record 88 (63/150): 89 multiplies only 27/51/5 weights by 0.75, 90 multiplies only those weights by 1.25, and 91 changes only 67 from 2.6 to 2.5. All other weights are preserved. Fixed 150, original seeds, temperature 1.0, 8 parallel, direct 16384 generation and SSE checkpoint recovery. Final reports include paired gains/losses versus 88 and manually reviewed diagnostic subsets for self-action/discovery, observation, team tradeoffs and contextual evidence. These are overlapping diagnostic subsets, not exhaustive subtype accuracy. User service: `musr-refine88.service`.

`musr-isolated88-20261127`: at user request, the previous refine88 service was stopped during candidate 91 with saved responses preserved. Candidate 92 changes only vector 27 from 1.0 to 1.25; 93 changes only 51 from 2.0 to 1.5; 94 changes 5 from 2.0 to 2.25 and 68 from 2.5 to 2.25. Other component weights remain identical to record 88. Same fixed 150, original seeds, temperature 1.0, 8 parallel and direct 16384 generation. No preliminary baseline rerun is scheduled; the user requested these three candidates first. Diagnostic subsets and paired comparisons against 88 are retained. User service: `musr-isolated88.service`.

`musr-local88-20261127`: candidates 95/96/97 use one fixed six-vector configuration across all subjects, without routing. Relative to 88, only 51 changes to 1.75 in 95, only 51 changes to 2.25 in 96, and only 27 changes to 0.75 in 97. Same fixed 150 cases, seeds, temperature 1.0, 8 parallel, direct 16384 generation and automatic checkpoint recovery. Reports compare paired gains/losses and diagnostic case subsets against 88. User service: `musr-local88.service`.

`musr-ablation-murder-20261127`: waits for local88 completion; 7 experiments on the fixed 60 murder cases including 224. ID98 is unsteered; IDs99-104 omit 27/51/5/66/67/68 respectively from 88, leaving all retained weights unchanged. Same seeds, temperature 1.0, 8 parallel, direct 16384 and streamed recovery. Final reports include paired scores, selected evidence-tradeoff cases, 224, token usage and recheck-marker counts. Full reasoning is retained for qualitative evidence-symmetry review; wrong answers or keyword counts alone do not diagnose confirmation bias. User service: `musr-ablation-murder.service`.

Scope correction for `musr-ablation-murder-20261127`: the user requested problematic cases, not the full murder subject. Final scope is the 11 manually reviewed cases 4,12,20,27,112,129,159,161,219,224,248; seven configurations produce 77 requests. The original 60-case manifest is preserved for audit and not used. Selection concerns evidence asymmetry, unsupported generalization and repeated rationalization; wrongness alone is not a criterion.
