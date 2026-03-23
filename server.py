from openreward.environments import Server
from satbench import SATBench

if __name__ == "__main__":
    server = Server([SATBench])
    server.run()
