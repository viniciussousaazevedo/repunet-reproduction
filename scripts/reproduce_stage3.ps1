$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path outputs | Out-Null

python scripts/run_simulation.py --scenario pd --steps 60 --reputation y --gossip y --sim-name paper_pd_with_repunet_run1 *> outputs/paper_pd_with_repunet_run1.log
python scripts/run_simulation.py --scenario pd --steps 60 --reputation n --gossip n --sim-name paper_pd_without_repunet_run1 *> outputs/paper_pd_without_repunet_run1.log

python scripts/run_simulation.py --scenario sign --steps 40 --reputation y --gossip y --sim-name paper_sign_with_repunet_run1 *> outputs/paper_sign_with_repunet_run1.log
python scripts/run_simulation.py --scenario sign --steps 40 --reputation n --gossip n --sim-name paper_sign_without_repunet_run1 *> outputs/paper_sign_without_repunet_run1.log

python scripts/run_simulation.py --scenario invest --steps 100 --reputation y --gossip y --sim-name paper_investment_with_repunet_run1 *> outputs/paper_investment_with_repunet_run1.log
python scripts/run_simulation.py --scenario invest --steps 100 --reputation n --gossip n --sim-name paper_investment_without_repunet_run1 *> outputs/paper_investment_without_repunet_run1.log

python scripts/analyze_etapa2_results.py
