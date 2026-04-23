import os
import numpy as np
import pandas as pd
import plaid
from plaid.api import plaid_api
from plaid.model.products import Products
from plaid.model.sandbox_public_token_create_request import SandboxPublicTokenCreateRequest
from plaid.model.item_public_token_exchange_request import ItemPublicTokenExchangeRequest
from plaid.model.accounts_get_request import AccountsGetRequest

class PlaidConnector:
    def __init__(self, client_id=None, secret=None, environment="sandbox", n_synthetic_users=50):
        self.client_id = client_id or os.environ.get("PLAID_CLIENT_ID")
        self.secret    = secret    or os.environ.get("PLAID_SECRET")
        self.n_users   = n_synthetic_users
        if not self.client_id or not self.secret:
            raise ValueError("Set PLAID_CLIENT_ID and PLAID_SECRET environment variables.")
        configuration = plaid.Configuration(
            host="https://sandbox.plaid.com",
            api_key={"clientId": self.client_id, "secret": self.secret},
        )
        self.client = plaid_api.PlaidApi(plaid.ApiClient(configuration))
        print(f"[PLAID] Connected to Plaid SANDBOX environment")

    def _get_one_real_account(self):
        try:
            req = SandboxPublicTokenCreateRequest(
                institution_id="ins_56",
                initial_products=[Products("auth")],
            )
            pub_token = self.client.sandbox_public_token_create(req)["public_token"]
            acc_token = self.client.item_public_token_exchange(
                ItemPublicTokenExchangeRequest(public_token=pub_token)
            )["access_token"]
            accounts = self.client.accounts_get(AccountsGetRequest(access_token=acc_token))["accounts"]
            return accounts
        except Exception as e:
            print(f"[PLAID] Warning: {e}")
            return []

    def get_customer_dataframe(self):
        print(f"[PLAID] Pulling live account data from Plaid sandbox ...")
        real_accounts = self._get_one_real_account()
        real_balance = 0
        real_products = 1
        if real_accounts:
            real_balance = sum(a["balances"]["current"] or 0 for a in real_accounts if a["balances"]["current"])
            real_products = len(set(str(a["type"]) for a in real_accounts))
            print(f"[PLAID] Live data: ${real_balance:,.2f} balance, {real_products} product types")
        rng = np.random.default_rng(42)
        n = self.n_users
        geographies = rng.choice(["France", "Germany", "Spain"], n, p=[0.5, 0.25, 0.25])
        ages        = rng.integers(18, 75, n)
        tenures     = rng.integers(0, 11, n)
        products    = rng.choice([1, 2, 3, 4], n, p=[0.5, 0.46, 0.03, 0.01])
        has_card    = rng.choice([0, 1], n, p=[0.3, 0.7])
        is_active   = rng.choice([0, 1], n, p=[0.49, 0.51])
        salaries    = rng.uniform(11, 200_000, n).round(2)
        base_balance = max(real_balance, 1000)
        balances = np.where(rng.random(n) < 0.3, 0, rng.uniform(base_balance * 0.1, base_balance * 3, n)).round(2)
        credit = rng.integers(350, 851, n)
        churn_prob = (0.05 + 0.15 * (geographies == "Germany") + 0.10 * (ages > 50) + 0.12 * (is_active == 0) + 0.08 * (products > 2) + 0.06 * (balances == 0) - 0.05 * (tenures > 5)).clip(0.02, 0.85)
        exited = (rng.random(n) < churn_prob).astype(int)
        df = pd.DataFrame({
            "CustomerId": rng.integers(15_000_000, 16_000_000, n),
            "CreditScore": credit,
            "Geography": geographies,
            "Gender": rng.choice(["Male", "Female"], n),
            "Age": ages,
            "Tenure": tenures,
            "Balance": balances,
            "NumOfProducts": products,
            "HasCrCard": has_card,
            "IsActiveMember": is_active,
            "EstimatedSalary": salaries,
            "Exited": exited,
        })
        print(f"[PLAID] {len(df):,} customers ready | Churn rate: {df['Exited'].mean()*100:.1f}% | Live Plaid balance anchor: ${real_balance:,.2f}")
        return df
