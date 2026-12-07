# Ethical considerations

1. **Synthetic only.** All data is generated; no real person, platform or account is analysed. TrustGraph is not a Meta/Instagram/X system and cannot identify real fake accounts.
2. **Decision support, not decision making.** Risk scores prioritise human review. No automatic suspension, ban or content action exists in the code, and the UI says so.
3. **False positives harm real people.** Genuine power users, new users and close friend groups look suspicious by design in this dataset. Any real deployment needs appeals, review quality checks and monitoring of error rates across user groups.
4. **No overclaiming.** Metrics are for synthetic data; the risk score is not a calibrated probability; explanations are rule-based descriptions, not proof of intent.
5. **Privacy & minimisation.** Real systems must limit data access, retention and purpose. Graph methods can expose sensitive associations (who interacts with whom); use access controls and aggregation.
6. **Fairness.** Behavioural features can correlate with language, region, disability or culture (e.g. night-time activity). Audit for disparate impact before use.
7. **Adversaries adapt.** Published thresholds are easy to evade; defences need continuous retraining and fresh signals.
8. **Transparency.** Every flagged account/group shows the evidence behind the flag so reviewers can disagree with it.
