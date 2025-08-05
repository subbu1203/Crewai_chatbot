import os
import json
import requests
import traceback
from flask import Flask, request, jsonify
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, CrewOutput
from langchain_openai import ChatOpenAI
from flasgger import Swagger, swag_from
from datetime import datetime, timedelta


# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Setup Flask app
app = Flask(__name__)
swagger = Swagger(app, template={
    "info": {
        "title": "SkillCapital Chatbot API",
        "version": "1.0.0",
        "description": "API for intelligent responses based on course and site context."
    }
})

# ===== Greeting Shortcuts =====
GREETINGS = {
    "hi": "👋 Hi there! I'm SkillCapital Assistant. Ask me about courses, pricing, or career paths!",
    "hello": "🙌 Hello! I can help you explore courses or pricing. What's on your mind?",
    "hey": "👋 Hey! Ready to discover new upskilling opportunities?"
}

# ===== Website Caching =====
_website_cache = {"data": None, "timestamp": None}

def get_website_data():
    global _website_cache
    now = datetime.now()
    if _website_cache["data"] and _website_cache["timestamp"] and now - _website_cache["timestamp"] < timedelta(minutes=10):
        return _website_cache["data"]

    try:
        url = "https://www.skillcapital.ai"
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=5)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, 'html.parser')
        data = []

        # Extract title
        title = soup.find('title')
        if title:
            data.append(f"[Title] {title.get_text(strip=True)}")

        # Extract meta description
        desc = soup.find('meta', attrs={'name': 'description'})
        if desc and desc.get('content'):
            data.append(f"[Description] {desc['content'].strip()}")

        # Extract structured content from main/body
        main = soup.find('main') or soup.find('body')
        seen = set()
        if main:
            for tag in main.find_all(['h1', 'h2', 'h3', 'p']):
                text = tag.get_text(strip=True)
                if text and len(text.split()) >= 5 and text not in seen:
                    seen.add(text)
                    label = tag.name.upper()
                    data.append(f"[{label}] {text}")

        # Limit to top 50 relevant lines
        scraped_data = "\n".join(data[:50])
        _website_cache["data"] = scraped_data
        _website_cache["timestamp"] = now

        return scraped_data or "No useful website data extracted."

    except Exception as e:
        print(f"❌ Error scraping website: {e}")
        return "No website data available."


# ===== Curriculum Loader =====
def load_course_curriculum():
    try:
        curriculum_path = os.path.join(os.path.dirname(__file__), 'course_curriculum.json')
        with open(curriculum_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data
    except Exception as e:
        print(f"❌ Failed to load curriculum: {e}")
        return {}

# ===== LLM Setup =====
llm = ChatOpenAI(model="gpt-4", temperature=0.4, api_key=OPENAI_API_KEY)

# ===== Agents =====
course_expert = Agent(
    role="Course Expert",
    goal="Provide clear and structured answers about SkillCapital's course content and structure",
    backstory="Expert in educational program design and technical upskilling paths",
    verbose=True,
    llm=llm
)

pricing_assistant = Agent(
    role="Pricing Assistant",
    goal="Help users understand SkillCapital's pricing, value, and affordability",
    backstory="Specialist in explaining course pricing models and offers in detail",
    verbose=True,
    llm=llm
)

summary_generator = Agent(
    role="Summary Generator",
    goal="Generate a final natural-language response combining course and pricing responses",
    backstory="Expert in user communication and formatting answers for conversational delivery",
    verbose=True,
    llm=llm
)

# ===== Tasks =====
def get_tasks(user_question: str, context: str, matched_courses):
    courses_str = json.dumps(matched_courses, indent=2)
    return [
        Task(
            description=f"""You are the Course Expert. A user asked: '{user_question}'.
Use this context to answer with course insights:
{context}""",
            agent=course_expert,
            expected_output="Explain course content, modules, duration, and outcomes."
        ),
        Task(
            description=f"""You are the Pricing Assistant. A user asked: '{user_question}'.
Use this context to explain pricing, payment plans, or say 'No pricing info needed.' if irrelevant:
{context}""",
            agent=pricing_assistant,
            expected_output="Give clear pricing, offers, or respond 'not requested'."
        ),
        Task(
            description=f"""You are the Summary Generator. Your goal is to produce a SINGLE LINE final response that answers the user's question clearly and briefly.

Use inputs from the Course Expert and Pricing Assistant and this course data:
{courses_str}

Format: One concise sentence (no bullet points, no line breaks).
Example: "The Python Bootcamp costs ₹999 and covers data science, machine learning, and Python basics.".

User question: "{user_question}"
""",
            agent=summary_generator,
            expected_output="One-sentence summary only."
        )
    ]

# ===== Response Formatter =====
def summarize_response(user_question, matched_courses, tasks):
    final_line = str(tasks[2].output) if tasks[2].output else "Sorry, no answer available."
    return {
        "response": final_line
    }

# ===== Crew Runner =====
def run_chatbot_crew(user_input: str, context_data: str, matched_courses):
    tasks = get_tasks(user_input, context_data, matched_courses)
    crew = Crew(
        agents=[task.agent for task in tasks],
        tasks=tasks,
        verbose=False
    )
    result: CrewOutput = crew.kickoff()

    print("\n✅ Agent Outputs:")
    for task in tasks:
        print(f"\n🔹 {task.agent.role} Output:\n{task.output}\n")

    return summarize_response(user_input, matched_courses, tasks)

# ===== Course Matcher =====
def find_relevant_courses(question, curriculum_data):
    matched = []
    q = question.lower()

    courses = []
    if isinstance(curriculum_data, dict) and "courses" in curriculum_data:
        raw_courses = curriculum_data["courses"]
        if isinstance(raw_courses, dict):
            courses = list(raw_courses.values())
        elif isinstance(raw_courses, list):
            courses = raw_courses

    for course in courses:
        if isinstance(course, dict):
            name = course.get("name", "").lower()
            if name and name in q:
                matched.append(course)

    return matched if matched else courses

# ===== Flask API =====
@app.route('/smart-chatbot', methods=['POST'])
@swag_from({
    'tags': ['Chatbot'],
    'summary': 'Get intelligent chatbot response',
    'description': 'This endpoint receives a user message and returns a concise, one-line chatbot reply.',
    'requestBody': {
        'required': True,
        'content': {
            'application/json': {
                'schema': {
                    'type': 'object',
                    'properties': {
                        'message': {
                            'type': 'string',
                            'example': "I'm looking for courses on data science",
                        }
                    },
                    'required': ['message']
                }
            }
        },
    },
    'responses': {
        '200': {
            'description': 'Successful response',
            'content': {
                'application/json': {
                    'schema': {
                        'type': 'object',
                        'properties': {
                            'response': {
                                'type': 'string',
                                'example': 'Check out our Data Science Bootcamp covering Python, ML, and more!'
                            }
                        }
                    }
                }
            }
        },
        '400': {
            'description': 'Missing message input',
        },
        '500': {
            'description': 'Internal server error'
        }
    }
})
def smart_chatbot():
    try:
        user_input = request.json.get("message", "").strip().lower()
        if not user_input:
            return jsonify({"error": "Message is required"}), 400

        # ===== Instant Reply for Greetings =====
        if user_input in GREETINGS:
            return jsonify({"response": GREETINGS[user_input]})

        # ===== Process full request =====
        website_info = get_website_data()
        curriculum_data = load_course_curriculum()
        matched_courses = find_relevant_courses(user_input, curriculum_data)

        curriculum_text = json.dumps(matched_courses, indent=2)
        context = f"{website_info}\n\nRelevant Courses:\n{curriculum_text}"

        response = run_chatbot_crew(user_input, context, matched_courses)

        return jsonify(response)

    except Exception as e:
        print("❌ Error in /smart-chatbot:")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ===== Main Runner =====
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))