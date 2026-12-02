#!/usr/bin/env python3
"""
Technology & Education Trend Analyser Sub-Agent
Analyzes technology trends and educational shifts affecting enrollment

Now with real-world data integration:
- Reddit API: Real-time sentiment from education subreddits (r/college, r/ApplyingToCollege, etc.)
- Urban Institute Education Data Portal API (IPEDS alternative credential data)
- Industry reports (Course Report, HolonIQ, MOOC platforms)
- Automatic fallback to hardcoded data

The agent now analyzes REAL discussions from Reddit to understand how people's perspectives
on college education are changing due to technology, alternatives, and AI.
"""

import anthropic
import os
import json
import sys
from pathlib import Path
from typing import Dict, Any, List
from dotenv import load_dotenv
from base_agent import BaseSubAgent

# Add data_fetchers to path
sys.path.insert(0, str(Path(__file__).parent / "data_fetchers"))

# Import data fetchers
try:
    from edtech_fetcher import EdTechFetcher
    FETCHERS_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  EdTech data fetcher not available: {e}")
    FETCHERS_AVAILABLE = False

load_dotenv()


class TechnologyEducationTrendAnalyser(BaseSubAgent):
    """
    Analyzes technology and education trends impact on enrollment

    Factors: online education, EdTech adoption, hybrid learning, credential alternatives

    Data Sources (with automatic fallback):
    1. Urban Institute Education Data Portal API (IPEDS alternative credentials)
    2. Industry Reports (Course Report bootcamp data, MOOC statistics)
    3. Fallback: Hardcoded historical data (2021-2025)
    """

    def __init__(self, use_real_data: bool = True, historical_data_path: str = None):
        """
        Initialize Technology & Education Trend Analyser Sub-Agent

        Args:
            use_real_data: If True, attempts to use real API data with fallback.
                          If False, uses only hardcoded data.
            historical_data_path: Path to historical raw posts JSON file
        """
        super().__init__("TechnologyEducationTrend")

        self.client = anthropic.Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
        self.model = "claude-sonnet-4-5-20250929"

        # Load historical raw posts if available
        self.historical_posts = self._load_historical_data(historical_data_path)

        # Initialize data fetcher
        self.use_real_data = use_real_data and FETCHERS_AVAILABLE
        if self.use_real_data:
            try:
                self.edtech_fetcher = EdTechFetcher()
                self.logger.info("✅ Real-world EdTech data fetcher initialized")
            except Exception as e:
                self.logger.warning(f"Failed to initialize EdTech fetcher: {e}")
                self.use_real_data = False
        else:
            self.logger.info("Using hardcoded data only")

    def _load_historical_data(self, data_path: str = None) -> Dict[int, List[Dict]]:
        """
        Load historical raw posts from JSON file

        Args:
            data_path: Path to raw posts JSON file

        Returns:
            Dictionary of posts by year
        """
        if data_path is None:
            # Try default locations
            possible_paths = [
                Path(__file__).parent / "data_fetchers" / "social_media_historical_raw_posts.json",
                Path(__file__).parent / "data_fetchers" / "test_with_raw_raw_posts.json",
                Path(__file__).parent / "data_fetchers" / "reddit_data_cache.json"
            ]

            for path in possible_paths:
                if path.exists():
                    data_path = str(path)
                    break

        if data_path and Path(data_path).exists():
            try:
                with open(data_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                posts_by_year = data.get('posts_by_year', {})
                # Convert string keys to int
                posts_by_year = {int(k): v for k, v in posts_by_year.items()}

                self.logger.info(f"✅ Loaded historical data: {len(posts_by_year)} years, "
                               f"{sum(len(posts) for posts in posts_by_year.values())} total posts")
                return posts_by_year

            except Exception as e:
                self.logger.warning(f"Failed to load historical data from {data_path}: {e}")

        self.logger.warning("No historical raw posts data found - will use hardcoded estimates")
        return {}

    def _analyze_raw_posts_with_llm(self, posts: List[Dict], year: int) -> Dict[str, Any]:
        """
        Use LLM to analyze raw Reddit posts and extract sentiment/trends

        Args:
            posts: List of raw Reddit posts
            year: Year being analyzed

        Returns:
            LLM-analyzed sentiment and trends
        """
        # Sample posts to fit in context window (use most upvoted/commented)
        sampled_posts = sorted(posts, key=lambda x: x.get('score', 0) + x.get('num_comments', 0), reverse=True)[:50]

        # Build post summaries
        post_samples = []
        for i, post in enumerate(sampled_posts[:20], 1):  # Use top 20 for analysis
            title = post.get('title', '')[:200]
            text = post.get('selftext', '')[:500]
            subreddit = post.get('subreddit', '')
            score = post.get('score', 0)

            post_samples.append(f"{i}. r/{subreddit} ({score} upvotes)\n   Title: {title}\n   Text: {text}")

        posts_text = "\n\n".join(post_samples)

        prompt = f"""Analyze these REAL Reddit posts from {year} about college education and extract key insights.

REDDIT POSTS FROM {year} (Top {len(post_samples)} by engagement):

{posts_text}

Based on these actual discussions, provide a comprehensive analysis:

1. **College Value Sentiment**: What's the overall sentiment about college being "worth it"?
   - Are people questioning college ROI?
   - What concerns are raised about cost, debt, value?

2. **Alternative Credentials**: How much interest/discussion is there about:
   - Bootcamps (coding bootcamps, intensive programs)
   - MOOCs (Coursera, Udemy, edX)
   - Self-taught paths
   - Certifications

3. **AI Impact on Education**: How is AI being discussed?
   - ChatGPT, AI tools for learning
   - AI making education more accessible
   - AI changing job requirements

4. **Online/Hybrid Learning**: What's the sentiment about:
   - Online classes
   - Hybrid models
   - Remote learning effectiveness

Provide analysis as JSON:
{{
    "college_value_sentiment": <-1.0 to 1.0 float>,
    "college_skepticism": "very_high|high|moderate|low",
    "alternative_credential_interest": "very_high|high|moderate|low",
    "ai_education_impact": "transformative|significant|emerging|minimal",
    "hybrid_online_sentiment": "positive|neutral|negative",
    "key_themes": ["theme1", "theme2", "theme3"],
    "representative_quotes": ["quote1", "quote2"],
    "analysis_summary": "<2-3 sentences summarizing the findings>"
}}

IMPORTANT: Base your analysis ONLY on the actual posts provided. Be accurate and objective."""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1500,
                temperature=0.2,
                system="You are an expert qualitative researcher analyzing social media discussions about higher education. Provide objective, data-driven insights based strictly on the content provided.",
                messages=[{"role": "user", "content": prompt}]
            )

            response_text = response.content[0].text
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1

            if json_start != -1 and json_end > json_start:
                analysis = json.loads(response_text[json_start:json_end])
                analysis['posts_analyzed'] = len(sampled_posts)
                analysis['year'] = year
                analysis['source'] = 'LLM Analysis of Raw Reddit Posts'
                return analysis
            else:
                raise ValueError("Failed to parse LLM response")

        except Exception as e:
            self.logger.error(f"LLM analysis failed: {e}")
            return {
                'college_value_sentiment': 0.0,
                'college_skepticism': 'unknown',
                'alternative_credential_interest': 'unknown',
                'ai_education_impact': 'unknown',
                'source': 'Error - using defaults'
            }

    def get_education_tech_trends(self, year: int) -> Dict[str, Any]:
        """
        Get education technology and trend context for the year

        Strategy:
        1. Use LLM to analyze raw Reddit posts if available (BEST)
        2. Try to fetch from EdTech API (IPEDS + industry data)
        3. Fall back to hardcoded data if all else fails

        Args:
            year: Year to get data for

        Returns:
            Dictionary with education technology indicators
        """
        # PRIORITY 1: Use raw posts with LLM analysis
        if year in self.historical_posts and len(self.historical_posts[year]) > 0:
            self.logger.info(f"✅ Using LLM analysis of {len(self.historical_posts[year])} raw posts for {year}")
            llm_sentiment = self._analyze_raw_posts_with_llm(self.historical_posts[year], year)

            # Combine with industry data (bootcamp stats, MOOC stats)
            industry_data = self._get_industry_data_only(year)

            # Merge LLM sentiment with industry stats
            return {
                **llm_sentiment,
                **industry_data,
                'data_sources': ['LLM Analysis of Raw Reddit Posts', 'Industry Reports']
            }

        # PRIORITY 2: Try real-time API data
        elif self.use_real_data:
            try:
                return self._get_real_edtech_data(year)
            except Exception as e:
                self.logger.warning(f"Failed to get real data, using fallback: {e}")
                return self._get_hardcoded_data(year)

        # PRIORITY 3: Hardcoded fallback
        else:
            return self._get_hardcoded_data(year)

    def _get_industry_data_only(self, year: int) -> Dict[str, Any]:
        """
        Get only industry statistics (bootcamp, MOOC data)
        No sentiment - just numbers

        Args:
            year: Year to get data for

        Returns:
            Industry statistics
        """
        industry_stats = {
            2021: {
                "bootcamp_graduates": 100000,
                "mooc_learners_millions": 220,
                "edtech_investment_billions": 20.8,
                "online_learning_penetration_pct": 75,
                "hybrid_adoption_pct": 40
            },
            2022: {
                "bootcamp_graduates": 58756,
                "mooc_learners_millions": 240,
                "edtech_investment_billions": 10.6,
                "online_learning_penetration_pct": 60,
                "hybrid_adoption_pct": 65
            },
            2023: {
                "bootcamp_graduates": 65909,
                "mooc_learners_millions": 260,
                "edtech_investment_billions": 3.0,
                "online_learning_penetration_pct": 55,
                "hybrid_adoption_pct": 70
            },
            2024: {
                "bootcamp_graduates": 73000,
                "mooc_learners_millions": 285,
                "edtech_investment_billions": 3.5,
                "online_learning_penetration_pct": 52,
                "hybrid_adoption_pct": 75
            },
            2025: {
                "bootcamp_graduates": 81000,
                "mooc_learners_millions": 310,
                "edtech_investment_billions": 4.0,
                "online_learning_penetration_pct": 50,
                "hybrid_adoption_pct": 78
            }
        }

        return industry_stats.get(year, industry_stats[2023])

    def _get_real_edtech_data(self, year: int) -> Dict[str, Any]:
        """
        Fetch real EdTech data from APIs

        Args:
            year: Year to fetch data for

        Returns:
            EdTech data from APIs

        Raises:
            Exception: If API calls fail
        """
        self.logger.info(f"Fetching real EdTech data for {year}")

        # Fetch from EdTech data fetcher
        edtech_data = self.edtech_fetcher.get_education_tech_trends(year, use_api=True)

        self.logger.info(f"✅ EdTech data: {edtech_data.get('source')}")

        return edtech_data

    def _get_hardcoded_data(self, year: int) -> Dict[str, Any]:
        """
        Get hardcoded fallback data

        Args:
            year: Year to get data for

        Returns:
            Hardcoded education technology data
        """
        tech_trends = {
            2021: {
                "online_learning_adoption": "very_high",
                "hybrid_model_prevalence": "high",
                "edtech_investment": "peak",
                "alternative_credentials": "emerging",
                "ai_in_education": "minimal",
                "remote_work_influence": "very_high",
                "bootcamp_competition": "growing",
                "mooc_enrollment": "high",
                "description": "Peak online learning due to COVID, hybrid models becoming norm, EdTech boom"
            },
            2022: {
                "online_learning_adoption": "high",
                "hybrid_model_prevalence": "very_high",
                "edtech_investment": "strong",
                "alternative_credentials": "growing",
                "ai_in_education": "emerging",
                "remote_work_influence": "high",
                "bootcamp_competition": "strong",
                "mooc_enrollment": "moderate",
                "description": "Return to in-person but hybrid remains, bootcamps competitive, microcredentials rise"
            },
            2023: {
                "online_learning_adoption": "moderate_high",
                "hybrid_model_prevalence": "high",
                "edtech_investment": "moderate",
                "alternative_credentials": "mainstream",
                "ai_in_education": "rapid_growth",
                "remote_work_influence": "moderate",
                "bootcamp_competition": "very_strong",
                "mooc_enrollment": "stable",
                "description": "ChatGPT revolution, AI literacy critical, bootcamps thriving, degree value questioned"
            },
            2024: {
                "online_learning_adoption": "moderate",
                "hybrid_model_prevalence": "normalized",
                "edtech_investment": "selective",
                "alternative_credentials": "mainstream",
                "ai_in_education": "integrated",
                "remote_work_influence": "moderate",
                "bootcamp_competition": "very_strong",
                "mooc_enrollment": "stable",
                "description": "AI tools integrated in learning, hybrid is default, alternative credentials competing"
            },
            2025: {
                "online_learning_adoption": "moderate",
                "hybrid_model_prevalence": "standard",
                "edtech_investment": "steady",
                "alternative_credentials": "established",
                "ai_in_education": "pervasive",
                "remote_work_influence": "normalized",
                "bootcamp_competition": "strong",
                "mooc_enrollment": "stable",
                "description": "AI-native education, credentials unbundling, skills-based hiring standard"
            }
        }

        if year in tech_trends:
            return tech_trends[year]
        else:
            self.logger.warning(f"No tech trend data for {year}, using 2023 default")
            default_data = tech_trends[2023].copy()
            default_data['year'] = year
            return default_data

    def analyze_with_llm(self, tech_data: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Use LLM to analyze tech/education trends impact on enrollment"""

        # Build trend summary with quantitative data if available
        trend_lines = [
            f"- Online Learning Adoption: {tech_data.get('online_learning_adoption', 'N/A')}",
            f"- Hybrid Model Prevalence: {tech_data.get('hybrid_model_prevalence', 'N/A')}",
            f"- EdTech Investment: {tech_data.get('edtech_investment', 'N/A')}",
            f"- Alternative Credentials: {tech_data.get('alternative_credentials', 'N/A')}",
            f"- AI in Education: {tech_data.get('ai_in_education', 'N/A')}",
            f"- Remote Work Influence: {tech_data.get('remote_work_influence', 'N/A')}",
            f"- Bootcamp Competition: {tech_data.get('bootcamp_competition', 'N/A')}",
            f"- MOOC Enrollment: {tech_data.get('mooc_enrollment', 'N/A')}",
        ]

        # Add quantitative metrics if available
        if 'bootcamp_graduates' in tech_data:
            trend_lines.append(f"- Bootcamp Graduates (Annual): {tech_data['bootcamp_graduates']:,}")
        if 'mooc_learners_millions' in tech_data:
            trend_lines.append(f"- MOOC Learners Worldwide: {tech_data['mooc_learners_millions']}M")
        if 'edtech_investment_billions' in tech_data:
            trend_lines.append(f"- EdTech Investment: ${tech_data['edtech_investment_billions']}B")
        if 'online_learning_penetration_pct' in tech_data:
            trend_lines.append(f"- Online Learning Penetration: {tech_data['online_learning_penetration_pct']}%")
        if 'hybrid_adoption_pct' in tech_data:
            trend_lines.append(f"- Hybrid Model Adoption: {tech_data['hybrid_adoption_pct']}%")

        # Add LLM-analyzed Reddit sentiment if available
        if 'source' in tech_data and 'LLM Analysis' in tech_data.get('source', ''):
            trend_lines.append(f"\n**REAL REDDIT POSTS ANALYSIS (LLM-Analyzed):**")
            trend_lines.append(f"- College Skepticism: {tech_data.get('college_skepticism', 'N/A')}")
            trend_lines.append(f"- Sentiment Score: {tech_data.get('college_value_sentiment', 'N/A')}")
            trend_lines.append(f"- Alternative Credential Interest: {tech_data.get('alternative_credential_interest', 'N/A')}")
            trend_lines.append(f"- AI Impact: {tech_data.get('ai_education_impact', 'N/A')}")
            trend_lines.append(f"- Hybrid/Online Sentiment: {tech_data.get('hybrid_online_sentiment', 'N/A')}")
            trend_lines.append(f"- Posts Analyzed: {tech_data.get('posts_analyzed', 0)}")
            if 'key_themes' in tech_data:
                trend_lines.append(f"- Key Themes: {', '.join(tech_data['key_themes'])}")
            if 'analysis_summary' in tech_data:
                trend_lines.append(f"- Summary: {tech_data['analysis_summary']}")
            if 'representative_quotes' in tech_data:
                trend_lines.append(f"- Sample Quotes:")
                for quote in tech_data['representative_quotes'][:2]:
                    trend_lines.append(f"  * \"{quote}\"")
        # Fallback to old Reddit sentiment format
        elif 'reddit_sentiment' in tech_data:
            reddit = tech_data['reddit_sentiment']
            trend_lines.append(f"\n**REDDIT EDUCATION SENTIMENT (Real Discussions):**")
            trend_lines.append(f"- College Skepticism Level: {reddit.get('college_skepticism', 'N/A')}")
            trend_lines.append(f"- College Value Sentiment: {reddit.get('college_value_sentiment', 'N/A')}")
            trend_lines.append(f"- Alternative Credential Interest: {reddit.get('alternative_credential_interest', 'N/A')}")
            trend_lines.append(f"- AI Education Impact (from posts): {reddit.get('ai_education_impact', 'N/A')}")
            trend_lines.append(f"- Posts Analyzed: {reddit.get('total_posts_analyzed', 0)}")
            trend_lines.append(f"- Subreddits: {', '.join(reddit.get('data_sources', []))}")

        # Add data source information
        if 'data_sources' in tech_data and tech_data['data_sources']:
            trend_lines.append(f"\n- Overall Data Sources: {', '.join(tech_data['data_sources'])}")

        trends_text = "\n".join(trend_lines)

        prompt = f"""
Analyze technology and education trends for {context['year']} and their impact on enrollment at {context['institution']}:

TECHNOLOGY & EDUCATION TRENDS:
{trends_text}
- Context: {tech_data.get('description', 'Technology trends analysis')}

IMPACT ON TRADITIONAL UNIVERSITY ENROLLMENT:

**NEGATIVE FACTORS:**
1. **Alternative Credentials**: Bootcamps, certificates, micro-credentials compete with degrees
2. **Online Options**: Students can learn remotely, don't need campus enrollment
3. **Skills-Based Hiring**: Reduces need for traditional 4-year degree
4. **Cost/Time**: Alternatives are cheaper and faster than full degree

**POSITIVE FACTORS:**
1. **Hybrid Flexibility**: Universities offering hybrid attract more students
2. **Degree Value**: Despite alternatives, degrees still valued by employers
3. **Career Services**: Universities provide holistic experience beyond courses
4. **Accreditation**: Employers still prefer accredited institutions

**AI IMPACT (2023+):**
- AI tools make learning more accessible (threat to traditional model)
- Universities integrating AI attract tech-savvy students (opportunity)
- Demand for AI skills drives enrollment in tech programs (positive)

Analyze the NET impact on enrollment:

Provide analysis as JSON:
{{
    "technology_outlook": "disruptive|transformative|enhancing|neutral",
    "outlook_description": "<1 sentence>",
    "enrollment_impact": "positive|negative|neutral",
    "impact_reasoning": "<brief explanation>",
    "key_factors": ["factor1", "factor2", "factor3"],
    "confidence": <0.0-1.0>
}}
"""

        response = self.client.messages.create(
            model=self.model,
            max_tokens=900,
            temperature=0.3,
            system="You are an education technology analyst and futurist specializing in higher education trends.",
            messages=[{"role": "user", "content": prompt}]
        )

        response_text = response.content[0].text
        json_start = response_text.find('{')
        json_end = response_text.rfind('}') + 1

        if json_start != -1 and json_end > json_start:
            return json.loads(response_text[json_start:json_end])
        else:
            raise ValueError("Failed to parse LLM response")

    def analyze(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze technology and education trends impact on enrollment"""

        year = context['year']

        tech_data = self.get_education_tech_trends(year)
        llm_analysis = self.analyze_with_llm(tech_data, context)

        # Build metrics dict with safe fallbacks
        metrics = {
            'technology_outlook': llm_analysis.get('technology_outlook', 'unknown'),
            'key_factors': llm_analysis.get('key_factors', [])
        }

        # Add fields from tech_data if available
        if 'online_learning_adoption' in tech_data:
            metrics['online_learning_adoption'] = tech_data['online_learning_adoption']
        if 'alternative_credentials' in tech_data:
            metrics['alternative_credentials'] = tech_data['alternative_credentials']
        elif 'alternative_credential_interest' in tech_data:
            metrics['alternative_credentials'] = tech_data['alternative_credential_interest']

        if 'ai_in_education' in tech_data:
            metrics['ai_in_education'] = tech_data['ai_in_education']
        elif 'ai_education_impact' in tech_data:
            metrics['ai_in_education'] = tech_data['ai_education_impact']

        if 'bootcamp_competition' in tech_data:
            metrics['bootcamp_competition'] = tech_data['bootcamp_competition']

        # Add college skepticism if from LLM analysis
        if 'college_skepticism' in tech_data:
            metrics['college_skepticism'] = tech_data['college_skepticism']

        return {
            'agent_name': self.name,
            'summary': f"Tech & education trend analysis for {year}: {llm_analysis['outlook_description']}",
            'enrollment_impact': llm_analysis['enrollment_impact'],
            'confidence': llm_analysis['confidence'],
            'metrics': metrics,
            'raw_data': {
                'year': year,
                'reasoning': llm_analysis['impact_reasoning'],
                'full_tech_data': tech_data
            }
        }


if __name__ == "__main__":
    print("🧪 Testing Technology & Education Trend Analyser Sub-Agent")
    print("=" * 50)

    agent = TechnologyEducationTrendAnalyser()

    context = {
        'institution': 'Texas A&M University',
        'year': 2023,
        'state': 'Texas'
    }

    try:
        result = agent.run(context)
        print("\n✅ Analysis Result:")
        print(json.dumps(result, indent=2))
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
