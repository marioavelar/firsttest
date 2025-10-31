"""
Exemplo de uso da estratégia de trading baseada em fatores

Este script demonstra como usar a estratégia com dados reais do mercado
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from strategy import ShortTermFactorStrategy
from backtest import Backtester


def download_data(tickers: list, start_date: str, end_date: str):
    """
    Baixa dados históricos para lista de tickers

    Args:
        tickers: Lista de tickers
        start_date: Data inicial (YYYY-MM-DD)
        end_date: Data final (YYYY-MM-DD)

    Returns:
        Tuple (prices DataFrame, volumes DataFrame)
    """
    print(f"Baixando dados para {len(tickers)} ações...")

    prices = pd.DataFrame()
    volumes = pd.DataFrame()

    for ticker in tickers:
        try:
            data = yf.download(ticker, start=start_date, end=end_date, progress=False)

            if not data.empty:
                prices[ticker] = data['Close']
                volumes[ticker] = data['Volume']

        except Exception as e:
            print(f"Erro ao baixar {ticker}: {e}")

    print(f"✓ Dados baixados com sucesso para {len(prices.columns)} ações")

    return prices, volumes


def main():
    """Função principal do exemplo"""

    print("\n" + "="*60)
    print("ESTRATÉGIA DE TRADING BASEADA EM FATORES")
    print("Holding Period Curto (1-5 dias)")
    print("="*60 + "\n")

    # Configuração
    # Lista de ações líquidas do S&P 500 (exemplo com tech stocks)
    tickers = [
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META',
        'NVDA', 'TSLA', 'JPM', 'V', 'WMT',
        'DIS', 'NFLX', 'PYPL', 'INTC', 'AMD',
        'CRM', 'ADBE', 'CSCO', 'PEP', 'KO',
        'NKE', 'MCD', 'BA', 'GE', 'F'
    ]

    # Período de análise (1 ano)
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')

    # Baixa dados
    prices, volumes = download_data(tickers, start_date, end_date)

    # Remove ações com dados insuficientes
    min_data_points = 200
    valid_tickers = prices.columns[prices.count() >= min_data_points]
    prices = prices[valid_tickers]
    volumes = volumes[valid_tickers]

    print(f"\nUsando {len(valid_tickers)} ações para backtest")
    print(f"Período: {start_date} até {end_date}\n")

    # Configura estratégia
    strategy = ShortTermFactorStrategy(
        holding_period=3,  # 3 dias
        top_n=10,  # Top 10 ações
        factor_weights={
            'momentum': 0.25,
            'mean_reversion': 0.30,
            'volatility': 0.20,
            'volume': 0.15,
            'rsi': 0.10
        }
    )

    print("Parâmetros da Estratégia:")
    print(f"  Holding Period:     {strategy.holding_period} dias")
    print(f"  Número de Ações:    {strategy.top_n}")
    print(f"  Pesos dos Fatores:")
    for factor, weight in strategy.factor_weights.items():
        print(f"    {factor:20s}: {weight:.2%}")

    # Executa backtest
    print("\n" + "-"*60)
    print("Executando backtest...")
    print("-"*60 + "\n")

    backtester = Backtester(
        strategy=strategy,
        initial_capital=100000,
        commission=0.001,  # 0.1%
        slippage=0.0005    # 0.05%
    )

    results = backtester.run(prices, volumes)

    # Mostra resultados
    backtester.print_summary(results)

    # Mostra últimos trades
    trades_df = backtester.get_trades_df()
    if not trades_df.empty:
        print("\nÚltimos 10 Trades:")
        print(trades_df.tail(10).to_string(index=False))

    # Mostra posições atuais
    if backtester.positions_history:
        last_positions = backtester.positions_history[-1]
        if last_positions:
            print("\n" + "="*60)
            print("POSIÇÕES ATUAIS")
            print("="*60)
            for ticker, qty in last_positions.items():
                current_price = prices[ticker].iloc[-1]
                position_value = qty * current_price
                print(f"{ticker:6s}: {qty:>10.2f} shares @ ${current_price:>8.2f} = ${position_value:>12,.2f}")

    # Tenta plotar (se matplotlib disponível)
    try:
        # Benchmark: buy and hold do índice (média das ações)
        benchmark = prices.mean(axis=1)
        backtester.plot_results(results, benchmark)
    except Exception as e:
        print(f"\nNão foi possível gerar gráficos: {e}")

    print("\n" + "="*60)
    print("Backtest concluído!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
