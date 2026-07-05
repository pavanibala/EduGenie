import os
import json
import google.generativeai as genai
from pydantic import BaseModel, Field
from typing import List

class MCQ(BaseModel):
    question: str = Field(description="The multiple-choice question.")
    options: List[str] = Field(description="List of 4 distinct choices/options.")
    correct_answer: str = Field(description="The correct answer, which must match one of the options exactly.")
    explanation: str = Field(description="A brief explanation of why this answer is correct.")

class QuizSchema(BaseModel):
    questions: List[MCQ] = Field(description="A list of exactly 3 multiple-choice questions.")

def generate_quiz(topic: str, difficulty: str = "medium") -> dict:
    """
    Generates a quiz consisting of exactly 3 MCQs on a given topic using Gemini 1.5 Pro.
    Leverages Gemini's structured JSON output capabilities for robust parsing.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {
            "success": False,
            "error": "GEMINI_API_KEY is not set. Please configure it to enable Quiz Generation."
        }
    
    genai.configure(api_key=api_key)
    
    try:
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        prompt = f"""You are EduGenie, an expert educator and assessment creator.
Generate a high-quality educational quiz on the topic: '{topic}' with a difficulty level of '{difficulty}'.
The quiz must contain exactly 3 multiple-choice questions. Each question must have exactly 4 options, a correct answer that matches one of the options exactly, and a helpful explanation.
"""
        
        # Requesting structured JSON matching our Pydantic schema
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                response_schema=QuizSchema
            )
        )
        
        quiz_data = json.loads(response.text)
        return {
            "success": True,
            "quiz": quiz_data.get("questions", [])
        }
        
    except Exception as e:
        print(f"Structured quiz generation failed: {e}. Trying text fallback...")
        try:
            # Fallback for older SDKs or unexpected validation errors
            model = genai.GenerativeModel('gemini-1.5-pro')
            fallback_prompt = f"""Create a quiz on the topic '{topic}' with difficulty '{difficulty}'.
Generate exactly 3 multiple-choice questions. For each question, provide 4 options, the correct answer, and an explanation.
Return the result strictly as a valid JSON object in the following format:
{{
  "questions": [
    {{
      "question": "Question text here?",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "correct_answer": "Option A",
      "explanation": "Why Option A is correct."
    }}
  ]
}}
Do not write any markdown code blocks, just raw JSON.
"""
            response = model.generate_content(fallback_prompt)
            text = response.text.strip()
            
            # Clean up markdown formatting if the model returned it
            if text.startswith("```json"):
                text = text.split("```json")[1].split("```")[0].strip()
            elif text.startswith("```"):
                text = text.split("```")[1].split("```")[0].strip()
                
            quiz_data = json.loads(text)
            return {
                "success": True,
                "quiz": quiz_data.get("questions", [])[:3]
            }
        except Exception as fallback_err:
            return {
                "success": False,
                "error": f"Quiz generation failed. Primary Error: {str(e)}. Fallback Error: {str(fallback_err)}"
            }
