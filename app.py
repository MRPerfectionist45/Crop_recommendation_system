from flask import Flask, request, render_template,jsonify
import numpy as np
import pickle

# Load the models and scalers
model = pickle.load(open('model.pkl', 'rb'))
sc = pickle.load(open('./standardscaler.pkl', 'rb'))
mx = pickle.load(open('minmaxscaler.pkl', 'rb'))

app = Flask(__name__)

@app.route('/')
def home():
    return render_template("home1.html")

@app.route('/predict', methods=['GET'])
def predict():
    # Render the form (index.html) when accessed via GET request
    return render_template("index.html")

@app.route("/form", methods=['POST'])
def brain():
    # Getting values from the form and converting to appropriate types
    try:
        N = float(request.form['Nitrogen'])
        P = float(request.form['Phosphorous'])
        K = float(request.form['potassium'])
        temp = float(request.form['Temperature'])
        humidity = float(request.form['Humidity'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['Rainfall'])
    except ValueError:
        return render_template('predict.html', prediction="Invalid input. Please enter numeric values.")
    
    # Create feature array for prediction
    feature_list = [N, P, K, temp, humidity, ph, rainfall]
    single_pred = np.array(feature_list).reshape(1, -1)

    # Apply transformations
    mx_features = mx.transform(single_pred)
    sc_mx_features = sc.transform(mx_features)

    # Make the prediction
    prediction = model.predict(sc_mx_features)

    # Crop mapping
    crop_dict = {1: "Rice", 2: "Maize", 3: "Jute", 4: "Cotton", 5: "Coconut", 6: "Papaya", 7: "Orange",
                 8: "Apple", 9: "Muskmelon", 10: "Watermelon", 11: "Grapes", 12: "Mango", 13: "Banana",
                 14: "Pomegranate", 15: "Lentil", 16: "Blackgram", 17: "Mungbean", 18: "Mothbeans",
                 19: "Pigeonpeas", 20: "Kidneybeans", 21: "Chickpea", 22: "Coffee"}

    # Check if prediction is valid and fetch the crop
    if prediction[0] in crop_dict:
        crop = crop_dict[prediction[0]]
        result = "{} is the best crop to be cultivated there.".format(crop)
    else:
        result = "Sorry, we could not determine the best crop to be cultivated with the provided data."

    # Render the result page
    return render_template('predict.html', prediction=result)
    # Sample chatbot responses
responses = {
    # 🌱 Soil Types and pH Levels for Different Crops
    "best soil for bananas": "Bananas grow best in rich, well-drained loamy soil with a pH of 5.5 to 7.0.",
    "best soil for rice": "Rice thrives in clayey soil that retains water, with a pH of 5.0 to 6.5.",
    "best soil for wheat": "Wheat prefers well-drained loamy soil with a pH of 6.0 to 7.5.",
    "best soil for maize": "Maize grows well in sandy loam to clay loam soil with a pH of 5.8 to 7.5.",
    "best soil for cotton": "Cotton requires black soil with good drainage and a pH of 6.0 to 7.5.",
    "best soil for tomatoes": "Tomatoes grow best in sandy loam soil with a pH of 6.0 to 6.8.",
    "best soil for potatoes": "Potatoes prefer sandy or sandy loam soil with a pH of 5.0 to 6.5.",
    "best soil for sugarcane": "Sugarcane grows well in deep loamy soil with a pH of 5.5 to 8.0.",
    "best soil for pulses": "Pulses grow well in loamy or clayey soil with good drainage and a pH of 6.0 to 7.5.",
    "best soil for mangoes": "Mango trees require deep, well-drained alluvial or loamy soil with a pH of 5.5 to 7.5.",
    "best soil for grapes": "Grapes prefer sandy loam or clay loam soil with a pH of 6.0 to 6.5.",
    "best soil for coffee": "Coffee grows well in deep, fertile volcanic soil with a pH of 6.0 to 6.5.",
    
    # 🌾 Crop Cultivation and Growth Conditions
    "rice cultivation": "Rice needs a warm climate, standing water, and a growing temperature of 20-30°C.",
    "grow wheat": "Wheat grows best in cool weather with moderate rainfall (50-100 cm).",
    "grow maize": "Maize thrives in warm climates with moderate rainfall (60-110 cm).",
    "grow cotton": "Cotton requires warm temperatures and 75-100 cm rainfall for good yield.",
    "grow sugarcane": "Sugarcane grows well in tropical climates with high humidity and irrigation support.",
    "grow pulses": "Pulses need well-drained soil and moderate irrigation to avoid root rot.",
    "best crops for sandy soil": "Peanuts, watermelon, carrots, and potatoes grow well in sandy soil.",
    "best crops for clay soil": "Rice, wheat, and soybeans are suitable for clay soil.",
    "best crops for black soil": "Cotton, sugarcane, and sorghum grow well in black soil.",
    
    # 🌿 Fertilizers and Nutrients for Crops
    "fertilizer for wheat": "Use nitrogen-rich fertilizers like urea and DAP for wheat growth.",
    "fertilizer for rice": "Apply nitrogen, phosphorus, and potassium fertilizers for better yield.",
    "fertilizer for maize": "Use nitrogen-based fertilizers like urea during early growth stages.",
    "fertilizer for sugarcane": "Sugarcane requires nitrogen, phosphorus, and organic manure for high yield.",
    "organic fertilizer options": "Cow dung, compost, and vermicompost are great organic fertilizers.",
    
    # 🦠 Crop Diseases and Pest Control
    "prevent fungal infection in rice": "Ensure proper water drainage and avoid over-watering.",
    "pests attacking wheat": "Use neem oil or mild insecticides to control aphids and termites.",
    "how to protect crops from insects": "Use organic pesticides, crop rotation, and proper irrigation.",
    "how to control locust attacks": "Use insecticides, natural predators, and early detection measures.",
    "prevent blight in tomatoes": "Avoid overhead watering and apply copper-based fungicides.",
    "protect potatoes from pests": "Use neem oil spray to prevent potato beetles.",
    
    # 💧 Irrigation and Watering
    "best irrigation method for vegetables": "Drip irrigation is best as it saves water and provides direct nourishment.",
    "how often should I water wheat": "Wheat requires watering at critical stages like tillering and flowering.",
    "how much water does rice need": "Rice requires standing water (about 5-10 cm) during most of its growth.",
    "best time to water plants": "Early morning or late evening to reduce evaporation.",
    
    # ☀️ Weather and Climate Adaptation
    "which crop is best for high temperatures": "Maize and sorghum are best for high temperatures and moderate rainfall.",
    "which crop is best for drought conditions": "Millets, sorghum, and pulses like chickpeas grow well in drought conditions.",
    "how to protect crops from heavy rains": "Use raised beds, mulching, and proper drainage systems.",
    "best crops for cold climates": "Wheat, barley, and potatoes grow well in cold temperatures.",
    
    # 🚜 General Farming Tips
    "what is crop rotation": "Crop rotation improves soil fertility and reduces pests.",
    "how to increase crop yield": "Use high-quality seeds, proper irrigation, and balanced fertilizers.",
    "benefits of organic farming": "Organic farming improves soil health and produces chemical-free crops.",
    "how to start dairy farming": "Choose high-yield cattle, provide proper nutrition, and maintain hygiene.",
    "how to make compost": "Use vegetable scraps, dry leaves, and cow manure in a compost pit."
}


@app.route("/chatbot", methods=["POST"])
def chatbot():
    user_message = request.json["message"].lower()

    for key in responses:
        if key in user_message:
            return jsonify({"response": responses[key]})

    return jsonify({"response": "I'm not sure about that. Try asking about crop growth, fertilizers, or diseases."})

@app.route("/chat")
def chat():
    return render_template("chatbot.html")
# 🌾 Crop Calendar Information
crop_calendar = {
    "Rice": {"Sowing": "June - July", "Growing": "July - October", "Harvesting": "October - December"},
    "Wheat": {"Sowing": "October - December", "Growing": "December - February", "Harvesting": "March - May"},
    "Maize": {"Sowing": "June - July / September - October", "Growing": "July - October", "Harvesting": "October - January"},
    "Sugarcane": {"Sowing": "February - March / September - October", "Growing": "12-18 months", "Harvesting": "October - April"},
    "Cotton": {"Sowing": "April - June", "Growing": "June - September", "Harvesting": "October - January"},
    "Pulses": {"Sowing": "June - July / October - November", "Growing": "2-3 months", "Harvesting": "September - January"},
    "Tomatoes": {"Sowing": "January - February / June - July", "Growing": "2-3 months", "Harvesting": "April - May / September - October"},
    "Mango": {"Flowering": "January - March", "Fruit Development": "April - May", "Harvesting": "May - July"},
    "Coffee": {"Sowing": "June - September", "Growing": "2-3 years", "Harvesting": "November - March"}
}

# Helper function to convert month name to number (1 = January, 2 = February, ...)
def get_month_number(month_name):
    month_map = {
        "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
        "July": 7, "August": 8, "September": 9, "October": 10, "November": 11, "December": 12
    }
    return month_map.get(month_name, 0)

# Check if month is within a given period (e.g., "June - July")
# Check if month is within a given period (e.g., "June - July")
def is_in_period(month, period):
    # If the period is empty or not in the correct format, skip it
    if not period or " - " not in period:
        return False

    # Handle multiple periods like "June - July / September - October"
    ranges = period.split(" / ")

    for r in ranges:
        r = r.strip()  # Remove any extra spaces around the period
        if " - " not in r:  # Skip any period that does not have the " - " separator
            continue
        
        start, end = r.split(" - ")

        start_month = get_month_number(start.strip())
        end_month = get_month_number(end.strip())

        if start_month <= month <= end_month:
            return True
    
    return False


# Flask route
@app.route("/crop-calendar")
def crop_calendar_view():
    months = {
        1: "January", 2: "February", 3: "March", 4: "April", 5: "May", 6: "June",
        7: "July", 8: "August", 9: "September", 10: "October", 11: "November", 12: "December"
    }
    
    crop_periods = {}
    for crop, details in crop_calendar.items():
        crop_periods[crop] = {}
        for month_num in range(1, 13):
            sowing = is_in_period(month_num, details.get("Sowing", ""))
            growing = is_in_period(month_num, details.get("Growing", ""))
            harvesting = is_in_period(month_num, details.get("Harvesting", ""))
            crop_periods[crop][month_num] = {"sowing": sowing, "growing": growing, "harvesting": harvesting}

    return render_template("crop_cal.html", crop_calendar=crop_calendar, crop_periods=crop_periods, months=months)

if __name__ == "__main__":
    app.run(debug=True)
