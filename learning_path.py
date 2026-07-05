import os
import google.generativeai as genai

def get_recommendations(topic: str, skill_level: str = "beginner", time_commitment: str = "30 mins/day", goals: str = "") -> dict:
    """
    Generates a personalized learning path recommendation using Gemini 1.5 Pro.
    Takes student parameters (topic, skill level, daily time availability, goals)
    and structures a custom educational syllabus/roadmap.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {
            "success": False,
            "error": "GEMINI_API_KEY is not set. Please configure it to enable Learning Path Recommendations."
        }
    
    genai.configure(api_key=api_key)
    
    try:
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        prompt = f"""You are EduGenie, a highly experienced academic counselor and curriculum developer.
Design a highly personalized learning path for the following student profile:

- Topic to Learn: {topic}
- Current Level: {skill_level}
- Daily Time Commitment: {time_commitment}
- Primary Goal: {goals if goals else "Acquiring a solid foundation and general competence in the subject."}

Format the response using clean Markdown. Include these specific sections:
1. 🎯 **Journey Overview**: Clear statement of where the student starts and where they will end up, with an estimated duration.
2. 🗺️ **Phase-by-Phase Syllabus**: Split the roadmap into 3-4 structured phases. For each phase include:
   - **Key Concepts to Master**
   - **Suggested Daily Routine** (tailored to {time_commitment})
   - **Self-Assessment Checkpoint** (what they should be able to do before moving on)
3. 📚 **Selected Resources**: Recommended books, websites, or documentation.
4. 🛠️ **Practical Projects/Exercises**: 2-3 hands-on tasks to build their portfolio or verify their learning.
"""
        
        response = model.generate_content(prompt)
        return {
            "success": True,
            "recommendations": response.text
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Failed to generate learning recommendations: {str(e)}"
        }
