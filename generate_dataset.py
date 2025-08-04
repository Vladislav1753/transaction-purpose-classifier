import random
import pandas as pd

category_templates = {
    "rent": ["Monthly apartment rent payment", "July studio rental", "August housing payment", "September apartment bill", "Rental fee", "Living expenses payment", "Apartment rental", "Current month's rent payment", "Apartment contribution", "Residence payment", "Lease rental payment", "Payment for rented housing", "Monthly rental payment", "Payment for rented apartment", "Living space payment", "Home rent", "Real estate rental payment", "Payment for housing use", "Apartment rental", "Quarterly rent"],
    "groceries": ["Supermarket grocery purchase", "Weekly food shop", "Auchan groceries", "Food payment", "Food and drinks", "Home shopping", "Fresh produce", "Food products", "Provision purchase", "Daily groceries", "Grocery store", "Dinner groceries", "Vegetables and fruits", "Dairy products", "Meat and fish", "Groceries", "Grocery receipt", "Food products", "Kitchen shopping", "Household groceries"],
    "utilities": ["June utility bill payment", "Electricity bill", "Water bill", "Gas payment", "July utilities", "Heating contribution", "Internet bill", "Phone payment", "Utility payments", "Electricity and water", "Provider service payment", "Home maintenance fee", "Utility expenses", "Light bill", "Home internet payment", "Housing maintenance contribution", "Landline phone payment", "Utility services", "Sewerage bill"],
    "subscription": ["Netflix subscription", "Monthly Spotify Premium payment", "Gym membership", "Bolt.Plus subscription", "iCloud storage payment", "Online cinema subscription", "Monthly VPN payment", "Educational platform subscription", "Music streaming service payment", "Magazine subscription", "License auto-renewal", "Software subscription", "Monthly subscription fee", "Food delivery service subscription", "Cloud storage payment", "Online course subscription", "Transport pass", "Paid app subscription", "News service subscription", "Annual subscription"],
    "transportation": ["Metro fare payment", "Bus ticket", "Taxi ride", "Car refueling", "Monthly pass", "Parking", "Train ticket", "Carsharing payment", "Scooter rental", "Tram ticket", "Parking payment", "Public transport fare", "Electric train ticket purchase", "Transportation expenses", "Taxi ride from airport", "Travel fare payment", "Air ticket purchase", "Car rental", "Minibus fare", "Toll road payment"],
    "entertainment": ["Cinema tickets", "Theater visit", "Favorite band concert", "Online game payment", "Bowling trip", "Museum visit", "Football match ticket", "Entertainment center", "Streaming service payment", "Show tickets", "Escape room", "Amusement park", "Circus tickets", "Book purchase", "Gaming platform subscription payment", "Exhibition ticket", "Gallery visit", "Leisure with friends", "Board game purchase", "Evening entertainment"],
    "dinner": ["Takeout food", "Restaurant dinner", "Cafe lunch", "Food delivery", "Coffee to go", "Business lunch", "Japanese restaurant dinner", "Pizza purchase", "Bakery breakfast", "Bar bill", "Fast food trip", "Lunch with colleagues", "Sushi delivery", "Coffee break", "Snack", "Burger purchase", "Ice cream", "Sweets from a pastry shop", "Tea party", "Food order via app", "Street food"],
    "salary": ["June salary", "Advance payment", "Wage payment", "Income from work", "Monthly salary accrual", "Salary", "Employer funds receipt", "Salary transfer", "Labor payment", "Payments under labor contract", "Earnings", "Income for month", "Remuneration for work", "Salary transfer", "Main income", "Salary accrual", "July payment", "Company salary", "Salary receipt", "Payment for work performed"],
    "healthcare": ["Pharmacy bill", "Doctor's appointment", "Pharmacy medicine purchase", "Dentist visit", "Lab test payment", "Specialist consultation", "Medical services", "Polyclinic visit", "Ultrasound payment", "Dental treatment", "Vitamin purchase", "Therapist visit", "Medical examination", "Hospital payment", "Vaccination", "Diagnostics", "Procedure payment", "Medications", "Pediatrician consultation", "Massage therapist service payment", "Medical supplies purchase"],
    "education": ["English course payment", "University tuition fee", "Textbook purchase", "Online course payment", "Math tutor", "Kindergarten payment", "School supplies", "Programming seminar", "Driving lessons", "School fee", "Additional classes", "Educational literature purchase", "Training payment", "Professional development courses", "Music education", "Educational services", "Club fee", "Educational platform subscription", "Exam preparation", "Master class payment"],
    "travel": ["Flight to NYC", "Flight ticket to Paris", "Hotel booking", "Train ticket to Kyiv", "Car rental during travel", "Excursion", "Overseas accommodation payment", "Airport transfer", "Tourist visa payment", "Cruise ticket", "Bicycle rental on vacation", "Souvenirs from trip", "Trip to the sea", "Europe trip", "Weekend hotel payment", "Intercity bus tickets", "Hostel accommodation", "Travel insurance", "Yacht rental", "Out-of-town trip", "Mountain retreat"],
    "shopping": ["New shoes", "Clothing purchase", "New smartphone", "Gift for friend", "Household appliances", "Stationery", "Footwear purchase", "Cosmetics", "Home goods", "Book", "Electronics", "Jewelry", "Sports apparel", "Children's toys", "Gadget purchase", "Decorations", "Hobby items", "Furniture", "Garden tools", "Accessories", "Perfume"]
}

def generate_samples(category_dict, noise_ratio=0.05):
    data = []
    for label, templates in category_dict.items():
        for _ in range(random.randint(90, 110)):
            purpose_text = random.choice(templates)
            if random.random() > 0.5:
                purpose_text = f"{purpose_text} {random.choice(['completed', 'done', 'paid'])}"
            data.append({
                "purpose_text": purpose_text,
                "transaction_type": label
            })
    num_noisy = int(len(data) * noise_ratio)
    for _ in range(num_noisy):
        data.append({
            "purpose_text": random.choice([
                "",
                None,
                "-",
                "?"
            ]),
            "transaction_type": random.choice(list(category_dict.keys()))
        })

    return pd.DataFrame(data)


df = generate_samples(category_templates)
df.to_csv("data/transactions.csv", index=False)