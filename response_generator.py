from openai import OpenAI

client = OpenAI(api_key="YOUR_API_KEY")

def generate_response(user_text, emotion, exercise):
    prompt = f"""
You are a professional emotional support assistant.

User emotion: {emotion}
User message: {user_text}

Respond with empathy and understanding.

Then naturally guide the user to do this exercise:
{exercise}

Make the response:
- human-like
- not robotic
- not repetitive
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content