import os
import google.generativeai as genai

# Configure GenAI at module import if key exists
if os.getenv("GEMINI_API_KEY"):
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def get_answer(question: str, context: str = "") -> str:
    """
    Answers an educational question using Gemini 1.5 Pro.
    Supports optional additional context (e.g. topic, grade level).
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "Error: GEMINI_API_KEY environment variable is not set. Please configure it to enable Question Answering."
    
    # Configure in case it wasn't set at module load time
    genai.configure(api_key=api_key)
    
    try:
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        prompt = f"""You are EduGenie, an expert educational AI tutor.
Answer the following question in a detailed, clear, and structured student-friendly manner.
Use formatting (bullet points, bold text, code blocks) to make the content highly readable and engaging.
If helpful, provide a quick real-world example to illustrate the concept.

Question: {question}
{"Context/Topic: " + context if context else ""}

Answer:"""
        
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error while calling Gemini API: {str(e)}"
