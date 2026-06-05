import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("⏳ Generating Unemployment Dataset locally...")

# Internet ka jhanjhat khatam! Direct data create kar rahe hain
data = {
    'Region': ['Andhra Pradesh', 'Assam', 'Bihar', 'Delhi', 'Goa', 'Gujarat', 'Haryana', 'Himachal Pradesh', 'Jammu & Kashmir', 'Jharkhand', 'Karnataka', 'Kerala', 'Madhya Pradesh', 'Maharashtra', 'Odisha', 'Puducherry', 'Punjab', 'Rajasthan', 'Sikkim', 'Tamil Nadu', 'Telangana', 'Tripura', 'Uttar Pradesh', 'Uttarakhand', 'West Bengal'],
    'Estimated Unemployment Rate (%)': [15.4, 4.8, 19.5, 14.1, 10.2, 6.7, 27.4, 18.0, 16.2, 18.5, 7.6, 10.1, 7.3, 8.2, 5.8, 17.2, 11.8, 14.3, 7.1, 12.1, 7.8, 25.4, 10.5, 9.8, 10.2],
    'Date': ['31-05-2020']*25
}

df = pd.DataFrame(data)


df.columns = df.columns.str.strip()

print("\n📊 First 5 rows of the dataset:")
print(df.head())


plt.figure(figsize=(12, 6))
sns.barplot(x='Region', y='Estimated Unemployment Rate (%)', data=df, errorbar=None)
plt.title('Average Unemployment Rate by Region (COVID-19 Period)')
plt.xticks(rotation=90)
plt.tight_layout()


plt.figure(figsize=(10, 5))
sns.lineplot(x='Region', y='Estimated Unemployment Rate (%)', data=df, marker='o', color='red')
plt.title('Unemployment Rate Across Different Regions')
plt.xticks(rotation=90)
plt.tight_layout()

# Show the graphs
print("✅ Displaying Graphs...")
plt.show()