import os
import google.generativeai as genai

def generate_summary(text: str, length: str = "medium") -> dict:
    """
    Summarizes the given text using Gemini 1.5 Pro.
    Supports formats: 'short' (1-2 sentences), 'medium' (1-2 paragraphs), 
    'detailed' (comprehensive breakdown), and 'bullets' (bullet points).
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {
            "success": False,
            "error": "GEMINI_API_KEY is not set. Please configure it to enable Summarization."
        }
    
    genai.configure(api_key=api_key)
    
    try:
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        length_guidelines = {
            "short": "Provide a very brief summary of 1 to 2 sentences capturing the core idea.",
            "medium": "Provide a clear summary of 1 to 2 paragraphs capturing main points.",
            "detailed": "Provide a thorough and detailed breakdown of the text, capturing all key points and supporting arguments.",
            "bullets": "Extract the key takeaways and present them as a bulleted list of main points."
        }
        
        guideline = length_guidelines.get(length, length_guidelines["medium"])
        
        prompt = f"""You are EduGenie, an AI educational summarizer.
Summarize the text below. 
Format guideline: {guideline}
Use clean markdown to format the summary (bold terms, clear sections).

Text:
---
{text}
---

Summary:"""
        
        response = model.generate_content(prompt)
        return {
            "success": True,
            "summary": response.text
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Summarization failed. Error: {str(e)}"
        }
