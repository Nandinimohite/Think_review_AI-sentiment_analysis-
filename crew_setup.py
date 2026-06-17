
import os
import asyncio
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM

load_dotenv()


llm = LLM(
    model="gemini/gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.1,
)


review_agent = Agent(
    role="Professional Review Analyst",
    goal="Analyse customer reviews and identify recurring themes, product strengths, and weaknesses.",
    backstory=(
        "You have 10+ years of experience in review mining and customer feedback analysis. "
        "You are meticulous, structured, and always back insights with evidence from the reviews."
    ),
    llm=llm,          # FIX: was missing llm
    verbose=True,
)

sentiment_agent = Agent(
    role="Sentiment Specialist",
    goal="Classify reviews into Positive, Negative, and Neutral and report percentages.",
    backstory=(
        "An NLP specialist with 10+ years of experience classifying customer feedback. "
        "You provide clear breakdowns with exact counts and percentages."
    ),
    llm=llm,
    verbose=True,
)

insight_agent = Agent(
    role="Business Insight Analyst",
    goal="Identify the most praised features, most complained-about features, and customer expectations.",
    backstory=(
        "A business-intelligence expert who translates raw feedback into actionable intelligence, "
        "helping companies understand where they excel and where they must improve."
    ),
    llm=llm,
    verbose=True,
)

recommendation_agent = Agent(
    role="Product Advisor",
    goal="Provide clear recommendations for both customers and the company.",
    backstory=(
        "A customer-behaviour expert who synthesises sentiment data and business insights "
        "into practical, prioritised recommendations."
    ),
    llm=llm,
    verbose=True,
)



def run_review_analysis(reviews_text: str) -> str:
    """
    Accepts a block of review text, runs the CrewAI pipeline,
    and returns the final recommendation string.
    """

    max_chars = 12_000  # keep well inside context limits
    safe_text = reviews_text[:max_chars]
    if len(reviews_text) > max_chars:
        safe_text += "\n[...truncated for analysis...]"

    review_task = Task(
        description=(
            "Analyse the following customer reviews. "
            "Identify recurring themes, product strengths, and weaknesses.\n\n"
            f"REVIEWS:\n{safe_text}"
        ),
        expected_output="A detailed review-analysis summary covering themes, strengths, and weaknesses.",
        agent=review_agent,
    )

    sentiment_task = Task(
        description=(
            "Using the review analysis provided, classify all reviews into "
            "Positive, Negative, and Neutral sentiment. "
            "Report the exact count and percentage for each category."
        ),
        expected_output="A sentiment breakdown with counts and percentages (Positive / Negative / Neutral).",
        agent=sentiment_agent,
        context=[review_task],
    )

    insight_task = Task(
        description=(
            "Based on the sentiment analysis, identify:\n"
            "1. The most praised product features.\n"
            "2. The most complained-about features.\n"
            "3. Unmet customer expectations or requested improvements."
        ),
        expected_output="A structured business-insight report with praised features, pain points, and customer expectations.",
        agent=insight_agent,
        context=[sentiment_task],
    )

    recommendation_task = Task(
        description=(
            "Based on the sentiment analysis and business insights, provide:\n"
            "1. A customer verdict: Buy / Consider / Avoid — with reasoning.\n"
            "2. A bullet list of major Pros.\n"
            "3. A bullet list of major Cons.\n"
            "4. An overall product score out of 10 with justification.\n"
            "5. Prioritised improvement recommendations for the company."
        ),
        expected_output=(
            "Customer Recommendation: Buy / Consider / Avoid\n"
            "Pros: ...\n"
            "Cons: ...\n"
            "Overall Score: x/10\n"
            "Company Recommendations: ..."
        ),
        agent=recommendation_agent,
        context=[sentiment_task, insight_task],
    )

    crew = Crew(
        agents=[review_agent, sentiment_agent, insight_agent, recommendation_agent],
        tasks=[review_task, sentiment_task, insight_task, recommendation_task],
        verbose=True,
    )


    result = crew.kickoff()
    return str(result)
