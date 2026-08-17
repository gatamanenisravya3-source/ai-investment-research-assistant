"""Small hand-written gold Q&A set derived from data/sample/, used by the eval scripts.

`expected_source` is not an LLM judgment — it's an accurate label I can state directly,
since I wrote both the question and the document it's answered from. It's what makes
src/eval/retrieval_comparison.py's hit-rate measurement real ground-truth IR evaluation
rather than another proxy score.
"""

GOLD_QA = [
    {
        "question": (
            "What was Solara Dynamics' gross margin in fiscal year 2025 and what drove "
            "the change?"
        ),
        "ground_truth": (
            "Solara's fiscal 2025 gross margin was 27.4%, up from 24.1% in fiscal 2024, "
            "driven by lower polysilicon input costs and manufacturing yield improvements, "
            "partially offset by tariffs on imported battery cells."
        ),
        "expected_source": "solara_dynamics_10k_2025.txt",
    },
    {
        "question": (
            "How much did Northbridge Robotics' Northbridge OS subscription revenue grow "
            "in fiscal year 2025?"
        ),
        "ground_truth": (
            "Northbridge OS subscription revenue grew 58% in fiscal year 2025 and "
            "represented 26% of total revenue, up from 20% the prior year."
        ),
        "expected_source": "northbridge_robotics_10k_2025.txt",
    },
    {
        "question": (
            "What full-year revenue guidance did Solara Dynamics give on its Q2 fiscal "
            "2026 earnings call?"
        ),
        "ground_truth": (
            "Solara raised full-year revenue guidance to $1.65 billion to $1.70 billion, "
            "from a prior range of $1.60 billion to $1.68 billion."
        ),
        "expected_source": "solara_dynamics_earnings_call_q2_2026.txt",
    },
    {
        "question": (
            "What percentage of revenue did Northbridge Robotics' top five customers "
            "represent in Q1 fiscal year 2026?"
        ),
        "ground_truth": (
            "Northbridge's top five customers represented approximately 31% of revenue "
            "in Q1 fiscal year 2026, down from 34% for full-year fiscal 2025."
        ),
        "expected_source": "northbridge_robotics_earnings_call_q1_2026.txt",
    },
    {
        "question": (
            "What did Solara Dynamics' Q1 fiscal 2026 shareholder letter say about "
            "capital allocation?"
        ),
        "ground_truth": (
            "Solara's Board authorized a new $150 million share repurchase program during "
            "Q1 fiscal 2026, to be balanced with continued investment in the solid-state "
            "battery program and Reno facility expansion."
        ),
        "expected_source": "solara_dynamics_q1_2026_shareholder_letter.txt",
    },
    {
        "question": (
            "What full-year revenue guidance did Northbridge Robotics give in its Q2 "
            "fiscal 2026 shareholder letter?"
        ),
        "ground_truth": (
            "Northbridge raised full-year fiscal 2026 revenue guidance to $860 million to "
            "$890 million, from a prior range of $845 million to $875 million."
        ),
        "expected_source": "northbridge_robotics_q2_2026_shareholder_letter.txt",
    },
]
