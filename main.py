from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
import requests
import json

# Load environment variables
load_dotenv()
deepseek_key = os.getenv("DEEPSEEK_API_KEY")
usda_api_key = os.getenv("USDA_API_KEY")

print("[DEBUG] DeepSeek Key:", deepseek_key[:8] + "..." if deepseek_key else "Not found")
print("[DEBUG] USDA Key:", usda_api_key[:8] + "..." if usda_api_key else "Not found")

# Initialize DeepSeek model
llm = ChatOpenAI(
    api_key=deepseek_key,
    base_url="https://api.deepseek.com/v1",
    model="deepseek-chat",  # DeepSeek-V3 chat model
    temperature=0.2,
    max_tokens=512
)


# 1. Define function to parse foods and amounts from user input using DeepSeek
def parse_food_amount(user_input: str) -> dict:
    prompt = f"""You are a helpful assistant that extracts food items and their amounts from natural language text.

    The input may contain specific quantities, vague descriptions, or meal sets (like "a McDonald's combo").  
    Your task is to:
    1. Identify all distinct food items and their amounts or descriptions as precisely as possible.
    2. Standardize each food name so it matches the closest official entry in the USDA FoodData Central database.
    3. If the amount is not explicitly specified, infer a reasonable estimate of the portion size based on your knowledge.
    4. Avoid vague terms like "some", "a few" — always give an estimated quantity (e.g., "1 cup", "150 g").
    5. When matching USDA names, use the singular form and the exact or closest USDA wording.

    Return ONLY a valid JSON array as plain text, with no code block markers, no extra words, no formatting.

    [
      {{"food": "USDA standardized food name", "amount": "amount description"}},
      ...
    ]

    Text: "{user_input}"
    """

    response = llm.invoke(prompt)
    print("[DEBUG] Model response for parsing:", response.content)  # print model raw response
    try:
        parsed = json.loads(response.content)
        return parsed
    except Exception as e:
        print("Failed to parse JSON:", e)
        return {}


# 2. Query USDA database for a food item
def query_usda(food_name: str) -> dict:
    headers = {"Content-Type": "application/json"}
    params = {
        "api_key": usda_api_key,
        "query": food_name,
        "pageSize": 1
    }
    search_url = "https://api.nal.usda.gov/fdc/v1/foods/search"
    resp = requests.get(search_url, headers=headers, params=params)
    if resp.status_code == 200:
        data = resp.json()
        if data.get("foods"):
            return data["foods"][0]
    print(f"No USDA data found for '{food_name}' or request failed with status {resp.status_code}.")
    return {}


# 3. Analyze nutritional values and provide rating
def analyze_nutrition(meal_info: list) -> str:
    summary_lines = []
    for item in meal_info:
        food = item.get("food")
        amount = item.get("amount")
        nutrients = item.get("nutrients", {})
        line = (
            f"{food} ({amount}): Calories {nutrients.get('calories', 'Unknown')} kcal, "
            f"Protein {nutrients.get('protein', 'Unknown')} g, "
            f"Fat {nutrients.get('fat', 'Unknown')} g, "
            f"Carbohydrates {nutrients.get('carbohydrates', 'Unknown')} g, "
            f"Fiber {nutrients.get('fiber', 'Unknown')} g"
        )
        summary_lines.append(line)
    summary_text = "\n".join(summary_lines)

    prompt = f"""Here is the detailed nutritional information for this meal:
{summary_text}

Please provide an overall nutrition score out of 10 and a brief explanation.
"""
    response = llm.invoke(prompt)
    return response.content


# 4. Main agent logic
def nutrition_agent(user_input: str):
    parsed_foods = parse_food_amount(user_input)
    if not parsed_foods:
        return "Sorry, I could not understand the foods and amounts you entered."

    meal_info = []
    for item in parsed_foods:
        food_name = item.get("food")
        amount = item.get("amount")
        usda_data = query_usda(food_name)
        nutrients = {}
        for nutrient in usda_data.get("foodNutrients", []):
            name = nutrient.get("nutrientName", "").lower()
            value = nutrient.get("value")
            if "energy" in name:
                nutrients["calories"] = value
            elif "protein" in name:
                nutrients["protein"] = value
            elif "fat" in name:
                nutrients["fat"] = value
            elif "carbohydrate" in name:
                nutrients["carbohydrates"] = value
            elif "fiber" in name:
                nutrients["fiber"] = value

        meal_info.append({
            "food": food_name,
            "amount": amount,
            "nutrients": nutrients
        })

    analysis = analyze_nutrition(meal_info)
    return analysis


if __name__ == "__main__":
    print("[AGENT] Please enter what you ate in this meal (e.g., 'I ate 2 eggs and a bowl of rice'):")
    user_input = input()
    result = nutrition_agent(user_input)
    print("\n[AGENT] Nutrition analysis and score:")
    print(result)
