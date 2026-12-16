"""Prompts for two-stage benchmark capability extraction.

Stage 1 decomposes each task into independent structural parts. Stage 2 groups
those parts into reusable, domain-independent capability archetypes and merges
near-duplicates across batches. A task may contribute more than one part.
"""

# ── Stage 1: task -> structural signatures of independent parts ──────────────

SIGNATURE_PROMPT = """\
ROLE
You are a structural analyst abstracting agent-benchmark tasks into domain-agnostic signatures.

TASK
Abstract one agent-benchmark task into one or more structural signatures. Because signatures from many tasks will later be compared with each other, each signature must capture only the task structure and nothing about its subject matter.

INPUT
TASK: {task}

GUIDANCE
Step 1, parts:
- A task may consist of several parts that can be done separately, with no information flowing from one to another, each producing its own reasoning product. Treat each such part separately.
- If the stages of the task feed one another, treat it as a single part.

Step 2, signature of each part:
- Separate the reasoning product from its enactment. Give every data object involved in determining the reasoning product a role label (R1, R2, ...) defined only by the function it plays (a given input, something to be inferred, a set of candidates, a condition, a source of evidence, the reasoning product); do not assign roles to external destinations or execution tools.
- Write each value first in your own words, then rewrite it so that no name of a real-world object, medium (including spatial, geometric or temporal framing), kind of quantity, or field of activity remains—only role labels and functional words—and return only the rewritten version.

OUTPUT FORMAT
Return ONLY one JSON object with exactly this form:
{{
  "parts": [
    {{
      "roles": "...",
      "dependency": "...",
      "operation": "...",
      "decision_output": "...",
      "external_effect": "...",
      "shortcut": "..."
    }}
  ]
}}
Each field must be one or two sentences:
- `roles`: the role labels and the function of each.
- `dependency`: how the pieces of evidence must be connected to determine the reasoning product.
- `operation`: what is done with the evidence beyond obtaining it, i.e., what would be missing if the reasoning product could simply be read off one piece of evidence.
- `decision_output`: the complete information determined by the operation, and what must hold between it and the roles.
- `external_effect`: what the original task does with that information afterward, or "none".
- `shortcut`: the simplest plausible way to skip that operation, and why its decision_output would be wrong."""

# ── Stage 2a: batch of part signatures -> candidate capability archetypes ────

SPLIT_PROMPT = """\
ROLE
You are a capability taxonomist deriving reusable capability archetypes for synthetic task generation and verification.

TASK
Derive reusable capability archetypes from a batch of structural signatures of task parts in an agent benchmark. The resulting archetypes will be used as sampling axes for generating new synthetic tasks and checking their answers.

INPUT
BENCHMARK: {benchmark}
SIGNATURES ({n_parts} total; each describes one independent part of a task; the number in brackets is the global part id):
{signatures}
SCOPE: {scope_note}

GUIDANCE
Definition of an archetype:
- An archetype is a capability defined by what is done to the roles, never by what the roles are in the world. Its name, description, and verify condition must stay valid when the subject matter, medium, or kind of quantity is replaced by any other, and must be written in role-level words.
- No examples or lists of variants in the prose fields.

Grouping criterion:
- Two parts belong to different archetypes if and only if generating a new instance would require connecting the evidence differently (dependency) or applying a different essential operation.
- Subject matter, kind of object, number of steps or conditions, difficulty, and the way the result is finally checked are not boundaries by themselves; how a result is checked follows from the dependency and the operation.
- An archetype is a reusable axis, so it must be supported by at least two signatures unless the benchmark is too small for that.
- Assign every signature id in this list to exactly one archetype. Do not invent ids that are not listed, and do not leave ids out.

Self-check:
- Before answering, verify that the final set has no near-duplicate archetypes, no vague or subject-specific descriptions, and covers every listed part id exactly once.

OUTPUT FORMAT
Return ONLY a JSON array where every object contains exactly these four keys:
[
  {{
    "archetype": "...",
    "archetype_desc": "...",
    "verify": "...",
    "member_part_ids": [1, 2]
  }}
]
- `archetype`: a snake_case name derived from the shared operation and dependency of its signatures.
- `archetype_desc`: one or two sentences saying what is given, what is done with it, and what is produced.
- `verify`: one sentence stating what must hold of a correct result, drawing on the shortcut fields of its signatures so that the shortcut fails it.
- `member_part_ids`: the global part ids (bracket numbers) of every signature in this archetype, with at least two ids."""

# ── Stage 2b: cross-batch candidate archetype merging ────────────────────────

MERGE_PROMPT = """\
ROLE
You are a capability taxonomist consolidating candidate capability archetypes across batches.

TASK
Merge candidate capability archetypes induced from separate batches of the same agent benchmark into a unified, deduplicated set of sampling axes for synthetic task generation and answer checking.

INPUT
BENCHMARK: {benchmark}
CANDIDATES ({n_candidates} total; each member_part_ids list holds global part ids already assigned in that batch):
{candidates}

GUIDANCE
Merging criterion:
- Merge candidates that share the same way of connecting evidence (dependency) and the same essential operation.
- Keep candidates apart when generating a new instance would require connecting the evidence differently or applying a different essential operation. Subject matter is not a boundary.

Membership preservation:
- When merging, member_part_ids is the sorted union of the merged candidates' ids.
- Every id that appears in the candidates must appear in exactly one output archetype. Do not invent ids.

Self-check:
- Before answering, verify that the merged set has no near-duplicate archetypes, keeps every description concrete and domain-agnostic, and preserves every input part id exactly once.

OUTPUT FORMAT
Return ONLY a JSON array where every object contains exactly these four keys:
[
  {{
    "archetype": "...",
    "archetype_desc": "...",
    "verify": "...",
    "member_part_ids": [1, 2]
  }}
]
- `archetype`: a snake_case name derived from the shared operation and dependency.
- `archetype_desc`: one or two sentences saying what is given, what is done with it, and what is produced, remaining valid if the subject matter is replaced.
- `verify`: one sentence stating what must hold of a correct result so that the shortcut fails it.
- `member_part_ids`: the sorted union of ids, with at least two ids."""

# ── Coverage repair for uncovered part signatures ──────────────────────────

COVER_PROMPT = """\
ROLE
You are a capability taxonomist repairing coverage gaps in an induced set of capability archetypes.

TASK
Assign uncovered structural signatures to existing capability archetypes when their dependency and essential operation match, or create new archetypes when they do not.

INPUT
BENCHMARK: {benchmark}
EXISTING ARCHETYPES:
{archetypes}
UNCOVERED SIGNATURES ({n_parts} total; the number in brackets is the global part id):
{signatures}

GUIDANCE
- Attach each uncovered signature to an existing archetype when its dependency and essential operation match; a leftover signature that matches an existing archetype must reuse that archetype name instead of standing alone.
- Create a new archetype only when no existing archetype matches; a new archetype requires at least two member_part_ids from the uncovered list.
- member_part_ids may contain only ids from the uncovered list, and every uncovered id must appear in exactly one returned archetype.

OUTPUT FORMAT
Return ONLY a JSON array where every object contains exactly these four keys:
[
  {{
    "archetype": "...",
    "archetype_desc": "...",
    "verify": "...",
    "member_part_ids": [1, 2]
  }}
]"""
