# Before the first public release

- [ ] Confirm repository name and approved source-code license; no license has been inferred.
- [ ] Confirm publication/redistribution rights to the original source snapshots, including the Drive folder.
- [ ] Copy the original nine floorsheet ZIPs and the original vendor OHLCV and fundamental dumps into `data/`.
- [ ] Generate `SHA256SUMS` from those approved inputs; archive the manifest with the release and upload with the data.
- [ ] Replace the author-only Google Drive placeholder in README with a real viewer link; test as a signed-out reviewer.
- [ ] Run the full reproduction locally using the original snapshot and review `verification.json` and logs. Do not suppress mismatch findings.
- [ ] Supply the final IEEE manuscript, map exact table/figure numbers, and verify original values against archived and newly reproduced results.
- [ ] Run the optional original export forensics if the corresponding raw sources are available and approved.
- [ ] Inspect `git status` / `git ls-files` for raw data, secrets or generated outputs; do not force-add ignored files.
- [ ] Confirm authors, affiliations, citation metadata and accurate AI-use disclosure.
- [ ] Add the approved license, create the public GitHub repository, tag the verified release, and optionally archive it with a DOI.

Do not publish unverified claims of exact numerical reproducibility. Publication and rights decisions belong to the authors.
