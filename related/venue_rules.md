# Venue rules on AI use (checked 2026-12-21/22)

Quotes are verbatim as returned when each page was opened. Where a page did not contain something, this says so.

## Bottom line for this project

- **F3ML and ICLR workshops require submissions to be "primarily human-authored".** A paper that is largely produced by an automated agent pipeline does not meet this, even with disclosure. The author has to write and own the argument. AI can assist with search, checking, code and editing, and that assistance must be disclosed.
- **Every venue below puts full responsibility on the author.** ICLR (since 2026) and arXiv (CS, since May 2026, per press reports) treat hallucinated references or unchecked LLM text as grounds for desk rejection or a ban. Every citation in references.bib marked UNVERIFIED must be checked by hand before submission.
- Keep one AI-use statement and adapt it per venue. ICLR 2027 requires it both in the paper and on the submission form.

---

## ICLR 2027 workshop: F3ML — "Formulations for the Future: Machine Learning Theory in the Age of LLMs"
Source: https://formulationsforthefuture.github.io/cfp.html

- "A one-day ICLR 2027 workshop in San Francisco on which ideas should shape ML theory over the next decade."
- Deadline: "February 1, 2027, 11:59pm AoE"
- Tracks: "Tiny/Short Papers (conceptual notes, up to 2 pages)." / "Regular Papers (research notes, up to 4 pages)." / "Page limits exclude references and optional appendices, for which there is no page limit."
- "Submissions must use the official ICLR 2027 LaTeX template"; "Papers must be submitted in PDF format through OpenReview." "…and must be anonymized for double-blind review."
- "This workshop is non-archival and will not have official proceedings." "Workshop submissions may be submitted to other venues, subject to the policies of those venues." "We do not accept submissions that have been accepted for publication at other venues with archival proceedings"
- **AI:** "Submissions to both tracks must be primarily human-authored and reflect original thought and analysis." "AI assistance is permitted, but authors must disclose substantive use of AI tools". Authors follow the ICLR 2027 AI Policy for Authors, and the AI disclosure statement does not count toward the page limit.
- Submission site: https://openreview.net/group?id=ICLR.cc/2027/Workshop/F3ML

Implication: a 4-page Regular paper plus an unlimited appendix fits the rebuilt theory. Because the workshop is non-archival, the paper can go to TMLR afterwards. The double-blind rule means the code link (github.com/vassu-v/…) and the Research Square preprint must not be referenced in an identifying way.

## ICLR 2027 — general workshop guidelines
Source: https://iclr.cc/Conferences/2027/WorkshopGuidelines

- Organizers are "recommended to follow the Policies on Large Language Model Usage at ICLR 2027," but may set their own.
- "AI assistance is permitted, but submissions must be primarily human-authored"
- Tiny/short papers: "AI-generated papers are not allowed for these formats." "The only exception is the Tiny Papers track, which does not permit AI-generated content"
- "the conference will provide tools to flag AI-generated papers, reviews, and meta-reviews."
- "Workshops should not primarily be a venue for work that has been previously published in other conferences" (including "the ICLR main track").

## ICLR 2027 — main conference
Sources: https://iclr.cc/Conferences/2027/CallForPapers, https://iclr.cc/Conferences/2027/AuthorGuidelines, https://iclr.cc/Conferences/2027/AIPolicyForAuthors

- Deadlines (passed): abstract "Sep 18, 2026 AOE", paper "Sep 25, 2026 AOE". So the main track is not an option for this cycle.
- Page limit: "the main text should be 9 pages or fewer."
- AI policy for authors (the page itself does not name a year; it is linked from the 2027 site):
  - "We ask that authors explicitly state how they used LLMs in their submission"
  - "we require authors to disclose AI use in a mandatory section in their paper" … "both in the paper's text as well as in the paper submission form"
  - "Ultimately the paper's authors are responsible for the contents of their submissions."
  - Violations "would be considered a Code of Ethics violation on the part of the paper's authors" and "might lead to desk rejection of the paper."
- Author guidelines also list "Required: AI use statement". Reciprocal reviewing: "all submissions must have at least one author who is registered to review at least 3 papers." Workshops without proceedings do not violate dual-submission.
- ICLR 2026 precedent on hallucinations (https://blog.iclr.cc/2025/11/19/iclr-2026-response-to-llm-generated-papers-and-reviews/): "Papers that make extensive usage of LLMs and do not disclose this usage will be desk rejected." / "hallucinations of this kind would be considered a Code of Ethics violation on the part of the paper's authors." / "We have been desk -rejecting, and will continue to desk -reject, any paper that includes such issues."

## TMLR
Source: https://jmlr.org/tmlr/editorial-policies.html

- "LLMs may be used as general-purpose assistive tools."
- "Whichever tools are used, authors are fully responsible for content on which they are listed as (co-) authors." "This includes, but is not limited to, content generated by LLMs that could be construed as plagiarism"
- "LLMs are not eligible for authorship."
- "Low-quality contributions (be they submissions or reviews) that appear to be largely LLM-generated will be closely examined"
- There is no separate mandatory disclosure section on this page. Include a short statement anyway.
- Prior work: "It is acceptable for a submission to overlap with the author's previous work if it was shared at venues" "such as workshops, or on preprint servers such as arXiv and bioRxiv." But "we do not accept submissions that are expanded versions of conference papers." A non-archival F3ML paper is fine.
- Review: "TMLR uses an open-reviewing, double-blind process."

## NeurIPS 2027
- Not announced. The NeurIPS LLM policy page (https://neurips.cc/public/LLM) showed only "NeurIPS policy for use of Large Language Models (LLMs)" and "Coming Soon" when read (cached 2026-12-17). Check again in spring 2027.
- NeurIPS 2026 had a blog post on AI-generated papers in the position-paper track (https://blog.neurips.cc/2026/06/02/ai-generated-papers-in-the-neurips-2026-position-paper-track/). It turned up in search but **was not opened**.

## arXiv
Sources: https://info.arxiv.org/help/endorsement.html; https://info.arxiv.org/help/moderation/index.html#policy-for-authors-use-of-generative-ai-language-tools; https://blog.arxiv.org/2026/10/01/updated-rate-limit-policy/; https://blog.arxiv.org/2025/12/10/updated-endorsement-policy-for-arxiv-mathematics/

**Endorsement**
- "arXiv requires that users be endorsed before submitting their first paper to arXiv or a new category."
- "Endorsers must have authored a certain number of papers within the *endorsement domain* of a subject area." "we only count papers that have been submitted between three months and five years ago."
- "some accounts with institutional email and claimed papers will still require personal endorsement."
- Edit on the Dec 2025 math post: "As of January 21, 2026, the endorsement policy has been updated for all arXiv sections." The math section stopped accepting institutional email as automatic endorsement on Dec 10, 2025. I did not read the details for CS, so assume a personal endorsement is needed.
- What an endorser confirms: "You should know the person that you endorse or you should see the paper that the person intends to submit." "The endorsement process is not peer review."
- How to ask: "it is inappropriate to email large numbers of potential endorsers at once" or "to repeatedly email the same endorser with a request for endorsement." "Only provide endorsement to authors seeking to submit their own work, not to third-parties or proxies."

**Generative AI policy**
- Authors must "continue to require authors to report in their work any significant use of sophisticated tools," and "we now include in particular text-to-text generative AI among those that should be reported"
- "by signing their name as an author of a paper, they each individually take full responsibility" … "and that output is included in scientific works, it is the responsibility of the author(s)."
- "generative AI language tools should not be listed as an author"
- Enforcement: "In cases where public papers are found to violate arXiv policy, we may withdraw the paper."

**2026 rate limit (Oct 1, 2026)**
- "arXiv now limits submitters to up to two submissions per calendar month, with a limit of three total active submissions"
- "arXiv policy permits authors to employ AI as a tool in support of their research" … "as long as it is disclosed and the research meets arXiv's standards of scholarly interest"

**CS one-strike rule (May 2026), secondary source only**
- TechCrunch (2026-05-16, https://techcrunch.com/2026/05/16/research-repository-arxiv-will-ban-authors-for-a-year-if-they-let-ai-do-all-the-work) reports that the CS section chair, Thomas Dietterich, announced: where a submission contains "incontrovertible evidence" that the authors did not check LLM output, such as hallucinated references or leftover prompts, the penalty is "a 1-year ban from arXiv", after which "subsequent arXiv submissions must first be accepted by a reputable peer-reviewed venue." I did not find this on an official arXiv page. Treat it as in force anyway.

## Suggested AI-use statement (adapt per venue)
"AI assistance (Anthropic Claude) was used for literature search, checking citations, drafting and editing text, and writing and debugging experiment code. The problem formulation, proofs and claims are the author's. The author verified every reference against its source and reran all reported experiments."
Only use this wording if it is true at submission time. The F3ML "primarily human-authored" rule means the author must actually write and own the argument.
