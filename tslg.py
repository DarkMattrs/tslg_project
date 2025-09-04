import numpy as np
import pandas as pd
import requests
from scipy.stats import norm
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import time

# ---------------- CONFIG ----------------
API_KEY = '0sIJNhqQclN17q8o1TgqdMFYHjrFxZnJ'
ticker = 'TSLA'
leverage = 2                       # TSLG is 2x leveraged
days_to_target = 30
max_retries = 3
target_price = 5.80                # your target buy price
base_url = 'https://api.polygon.io/v2/aggs/ticker/'

# ---------------- DATE RANGE ----------------
end_date = datetime.today()
start_date = end_date - timedelta(days=180)  # last ~6 months
start_str = start_date.strftime('%Y-%m-%d')
end_str = end_date.strftime('%Y-%m-%d')

# ---------------- DOWNLOAD DATA ----------------
def fetch_historical_data():
    url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/day/{start_str}/{end_str}?apiKey={API_KEY}"
    for attempt in range(max_retries):
        try:
            response = requests.get(url)
            data = response.json()
            if 'results' in data:
                df = pd.DataFrame(data['results'])
                df['timestamp'] = pd.to_datetime(df['t'], unit='ms')
                df.set_index('timestamp', inplace=True)
                return df
            else:
                print(f"Attempt {attempt+1} failed: {data.get('error', 'No results')}")
                time.sleep(5)
        except Exception as e:
            print(f"Attempt {attempt+1} failed: {e}")
            time.sleep(5)
    return pd.DataFrame()

# ---------------- CALCULATIONS ----------------
def calculate_probabilities(df, drop_percent_list):
    df['daily_return'] = df['c'].pct_change()
    tsla_daily_vol = df['daily_return'].std()
    tslg_daily_vol = tsla_daily_vol * leverage

    current_price_tsla = df['c'].iloc[-1]
    current_price_tslg = 6.29  # replace with actual TSLG price if known

    probabilities = {}
    prices_after_drop = {}
    dollar_drops = {}

    for drop in drop_percent_list:
        z_score = -drop / (tslg_daily_vol * np.sqrt(days_to_target))
        prob = norm.cdf(z_score)
        probabilities[drop] = prob
        prices_after_drop[drop] = current_price_tslg * (1 - drop)
        dollar_drops[drop] = current_price_tslg - prices_after_drop[drop]

    return current_price_tsla, current_price_tslg, probabilities, prices_after_drop, dollar_drops

# ---------------- MAIN ----------------
if __name__ == "__main__":
    data = fetch_historical_data()
    if not data.empty:
        drop_range = np.arange(0, 0.205, 0.005)
        current_price_tsla, current_price_tslg, probs, prices, dollar_drops = calculate_probabilities(data, drop_range)

        print(f"Current price of TSLA: ${current_price_tsla:.2f}")
        print(f"Current price of TSLG: ${current_price_tslg:.2f}\n")
        print("Drop % | Dollar Drop | TSLG Price | Probability")
        print("-----------------------------------------------")

        target_drop_percent = None
        for drop in drop_range:
            price = prices[drop]
            if price <= target_price and target_drop_percent is None:
                target_drop_percent = drop
            marker = "<-- Target" if price <= target_price else ""
            print(f"{drop*100:5.1f}% | ${dollar_drops[drop]:5.2f}     | ${price:5.2f}   | {probs[drop]*100:6.2f}% {marker}")

        # Plot probability curve
        plt.figure(figsize=(10,6))
        plt.plot([d*100 for d in drop_range], [p*100 for p in probs.values()], marker='o', label='Drop Probability')

        # Highlight target price
        if target_drop_percent is not None:
            target_prob = probs[target_drop_percent]*100
            plt.axvline(x=target_drop_percent*100, color='red', linestyle='--', label=f'Target ${target_price:.2f}')
            plt.text(target_drop_percent*100, target_prob + 2, f'Target\n${target_price:.2f}\n{target_prob:.2f}%', color='red', ha='center')

        plt.title(f'Probability of TSLG Drop vs % Drop in Next {days_to_target} Days')
        plt.xlabel('Percentage Drop (%)')
        plt.ylabel('Probability (%)')
        plt.grid(True)
        plt.legend()
        plt.show()
    else:
        print("Failed to retrieve historical data.")
