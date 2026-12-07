import json
import random

with open("schema.json", "r", encoding="utf-8") as f:
    schema = json.load(f)

system_prompt = schema["system_prompt"]

random.seed(42)

landlords = ["Rajesh Sharma", "Suresh Reddy", "Anita Nair", "Vikram Malhotra", "Meena Iyer", "Prakash Patel"]
tenants = ["Amit Verma", "Priya Menon", "Karan Joshi", "Sneha Das", "Rohan Kulkarni", "Divya Rao"]
cities = ["Bengaluru, Karnataka", "Hyderabad, Telangana", "Pune, Maharashtra", "Chennai, Tamil Nadu", "Bhubaneswar, Odisha", "Mumbai, Maharashtra"]
companies = ["TechNova Solutions Pvt. Ltd.", "Apex FinServe India Ltd.", "Vayu Systems LLP", "Deccan Logistics Pvt. Ltd.", "Kaveri Digital Works"]
clients = ["Arjun Mehta", "Neha Kapoor", "Siddharth Sen", "Pooja Agarwal", "Varun Choudhary"]

samples = []

for i in range(34):
    landlord = random.choice(landlords)
    tenant = random.choice(tenants)
    city = random.choice(cities)
    rent = random.choice([12000, 15000, 18000, 22000, 25000, 30000])
    deposit = rent * random.choice([3, 5, 6, 10])
    lock_in = random.choice([6, 9, 11, 12])
    notice = random.choice([1, 2, 3])
    escalation = random.choice([5, 7, 10])

    q_rent = f"The Tenant shall pay a monthly rent of Rs. {rent} on or before the 5th day of every calendar month."
    q_deposit = f"The Tenant has paid an interest-free refundable security deposit of Rs. {deposit} to the Landlord."
    q_lockin = f"Both parties agree to a mandatory lock-in period of {lock_in} months, and either party may terminate thereafter by giving {notice} months prior written notice."

    excerpt = (
        f"RENTAL AGREEMENT executed at {city} between {landlord} (Landlord) and {tenant} (Tenant). "
        f"{q_rent} {q_deposit} {q_lockin} Rent shall increase by {escalation}% upon renewal."
    )

    if lock_in >= 11:
        lock_risk = "High - Long lock-in period; vacating early may forfeit your security deposit."
    else:
        lock_risk = "Medium - Verify early exit penalty before signing."

    output_obj = [
        {
            "field_name": "Monthly Rent",
            "required_info": f"Rs. {rent} due by 5th of every month",
            "plain_english": f"You must pay Rs. {rent} every month by the 5th.",
            "exact_clause_quote": q_rent,
            "risk_flag": "Low - Standard monthly rent payment term."
        },
        {
            "field_name": "Security Deposit",
            "required_info": f"Rs. {deposit} (interest-free, refundable)",
            "plain_english": f"You pay Rs. {deposit} upfront, which is returned when you leave.",
            "exact_clause_quote": q_deposit,
            "risk_flag": "Medium - Confirm deduction rules for painting or damages."
        },
        {
            "field_name": "Lock-in Period",
            "required_info": f"{lock_in} months lock-in; {notice} months notice",
            "plain_english": f"You cannot leave for {lock_in} months and must give {notice} months written notice after that.",
            "exact_clause_quote": q_lockin,
            "risk_flag": lock_risk
        }
    ]

    samples.append({
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Analyze this legal excerpt and extract the form details:\n\n{excerpt}"},
            {"role": "assistant", "content": json.dumps(output_obj, ensure_ascii=False)}
        ]
    })

for i in range(33):
    comp = random.choice(companies)
    person = random.choice(clients)
    city = random.choice(cities)
    years = random.choice([2, 3, 5])
    penalty = random.choice(["Rs. 5,00,000", "Rs. 10,00,000", "actual liquidated damages"])
    return_days = random.choice([7, 14, 15, 30])

    q_dur = f"The Receiving Party shall keep all Confidential Information strictly confidential for a period of {years} years from the Effective Date."
    q_ret = f"Upon termination, the Receiving Party must return or permanently destroy all confidential records within {return_days} days."
    q_pen = f"Any unauthorized disclosure shall make the Receiving Party liable for {penalty} under the courts of {city}."

    excerpt = (
        f"NON-DISCLOSURE AGREEMENT between {comp} (Disclosing Party) and {person} (Receiving Party). "
        f"{q_dur} {q_ret} {q_pen}"
    )

    output_obj = [
        {
            "field_name": "Confidentiality Duration",
            "required_info": f"{years} years from Effective Date",
            "plain_english": f"You must keep the company's private information secret for {years} years.",
            "exact_clause_quote": q_dur,
            "risk_flag": "Medium - Obligation continues even after the project or job ends."
        },
        {
            "field_name": "Return or Destruction of Data",
            "required_info": f"Within {return_days} days of termination",
            "plain_english": f"You must delete or return all private files within {return_days} days of ending the agreement.",
            "exact_clause_quote": q_ret,
            "risk_flag": "Low - Standard data return requirement."
        },
        {
            "field_name": "Breach Penalty / Remedies",
            "required_info": f"{penalty}; Jurisdiction: {city}",
            "plain_english": f"Leaking confidential info can result in a fine of {penalty} handled in {city} courts.",
            "exact_clause_quote": q_pen,
            "risk_flag": "High - Direct financial penalty for accidental or intentional leaks."
        }
    ]

    samples.append({
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Analyze this legal excerpt and extract the form details:\n\n{excerpt}"},
            {"role": "assistant", "content": json.dumps(output_obj, ensure_ascii=False)}
        ]
    })

for i in range(33):
    provider = random.choice(companies)
    borrower = random.choice(clients)
    city = random.choice(cities)
    amount = random.choice([50000, 100000, 250000, 500000])
    rate = random.choice([10, 12, 14, 18])
    late_fee = random.choice([2, 3, 5])
    months = random.choice([12, 24, 36])

    q_amt = f"The Lender agrees to disburse a principal loan amount of Rs. {amount} at an annual interest rate of {rate}%."
    q_rep = f"The Borrower shall repay the full amount in equal monthly installments over {months} months."
    q_late = f"Delayed payments shall attract a late payment penalty of {late_fee}% per month on the overdue installment."

    excerpt = (
        f"LOAN AGREEMENT executed at {city} between {provider} (Lender) and {borrower} (Borrower). "
        f"{q_amt} {q_rep} {q_late}"
    )

    output_obj = [
        {
            "field_name": "Principal Amount / Service Fee",
            "required_info": f"Rs. {amount} at {rate}% annual interest",
            "plain_english": f"You are borrowing Rs. {amount} with {rate}% yearly interest.",
            "exact_clause_quote": q_amt,
            "risk_flag": "Medium - Confirm whether interest is flat or reducing balance."
        },
        {
            "field_name": "Repayment / Delivery Deadline",
            "required_info": f"{months} monthly installments",
            "plain_english": f"You must pay back the loan in monthly parts over {months} months.",
            "exact_clause_quote": q_rep,
            "risk_flag": "Low - Standard EMI repayment schedule."
        },
        {
            "field_name": "Late Payment Penalty",
            "required_info": f"{late_fee}% per month on overdue amount",
            "plain_english": f"Missing a payment date adds an extra {late_fee}% monthly penalty.",
            "exact_clause_quote": q_late,
            "risk_flag": "High - Monthly penalties compound quickly if you miss an EMI."
        }
    ]

    samples.append({
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Analyze this legal excerpt and extract the form details:\n\n{excerpt}"},
            {"role": "assistant", "content": json.dumps(output_obj, ensure_ascii=False)}
        ]
    })

with open("data/indian_100.jsonl", "w", encoding="utf-8") as f:
    for item in samples:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("Saved Indian legal examples to data/indian_100.jsonl:", len(samples))