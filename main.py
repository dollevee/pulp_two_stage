import os
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple
import pandas as pd
import pulp
from typing import Optional


@dataclass
class InputData:
    consumers: List[str]
    stage1: List[str]
    stage2: List[str]

    demand: Dict[str, float]
    capacity_stage1: Dict[str, float]
    capacity_stage2: Dict[str, float]

    open_cost_stage1: Dict[str, float]
    open_cost_stage2: Dict[str, float]

    cost_1_2: Dict[Tuple[str, str], float]
    cost_2_c: Dict[Tuple[str, str], float]


@dataclass
class Solution:
    
    objective_value: Optional[float]
    solve_time: float

    opened_stage1: List[str]
    opened_stage2: List[str]

    flow_1_2: Dict[Tuple[str, str], float]
    flow_2_c: Dict[Tuple[str, str], float]


def read_input_data(data_dir: str) -> InputData:
    consumers_df = pd.read_csv(os.path.join(data_dir, "consumers.csv"))
    stage1_df = pd.read_csv(os.path.join(data_dir, "plants_stage1.csv"))
    stage2_df = pd.read_csv(os.path.join(data_dir, "plants_stage2.csv"))
    cost_1_2_df = pd.read_csv(os.path.join(data_dir, "cost_1_2.csv"))
    cost_2_c_df = pd.read_csv(os.path.join(data_dir, "cost_2_C.csv"))

    consumers = consumers_df["id"].astype(str).tolist()
    stage1 = stage1_df["id"].astype(str).tolist()
    stage2 = stage2_df["id"].astype(str).tolist()

    demand = dict(zip(consumers_df["id"].astype(str), consumers_df["demand"].astype(float)))
    capacity_stage1 = dict(zip(stage1_df["id"].astype(str), stage1_df["capacity"].astype(float)))
    capacity_stage2 = dict(zip(stage2_df["id"].astype(str), stage2_df["capacity"].astype(float)))

    open_cost_stage1 = dict(zip(stage1_df["id"].astype(str), stage1_df["open_cost"].astype(float)))
    open_cost_stage2 = dict(zip(stage2_df["id"].astype(str), stage2_df["open_cost"].astype(float)))

    cost_1_2 = {
        (str(row["i_id"]), str(row["j_id"])): float(row["cost"])
        for _, row in cost_1_2_df.iterrows()
    }

    cost_2_c = {
        (str(row["j_id"]), str(row["r_id"])): float(row["cost"])
        for _, row in cost_2_c_df.iterrows()
    }

    data = InputData(
        consumers=consumers,
        stage1=stage1,
        stage2=stage2,
        demand=demand,
        capacity_stage1=capacity_stage1,
        capacity_stage2=capacity_stage2,
        open_cost_stage1=open_cost_stage1,
        open_cost_stage2=open_cost_stage2,
        cost_1_2=cost_1_2,
        cost_2_c=cost_2_c,
    )

    return data


def solve_exact_milp(data: InputData, time_limit: Optional[int] = None) -> Solution:
    model = pulp.LpProblem("Two_Stage_Facility_Location", pulp.LpMinimize)

    # x_i
    open_stage1 = pulp.LpVariable.dicts(
        name="open_stage1",
        indices=data.stage1,
        lowBound=0,
        upBound=1,
        cat=pulp.LpBinary,
    )

    # y_j
    open_stage2 = pulp.LpVariable.dicts(
        name="open_stage2",
        indices=data.stage2,
        lowBound=0,
        upBound=1,
        cat=pulp.LpBinary,
    )

    # x_ij
    flow_1_2 = pulp.LpVariable.dicts(
        name="flow_1_2",
        indices=[(i, j) for i in data.stage1 for j in data.stage2],
        lowBound=0,
        cat=pulp.LpContinuous,
    )

    # x_jr
    flow_2_c = pulp.LpVariable.dicts(
        name="flow_2_c",
        indices=[(j, r) for j in data.stage2 for r in data.consumers],
        lowBound=0,
        cat=pulp.LpContinuous,
    )

    # min Z = sum g1_i*x_i + sum g2_j*y_j + sum c_ij*x_ij + sum d_jr*x_jr
    model += (
        pulp.lpSum(data.open_cost_stage1[i] * open_stage1[i] for i in data.stage1)
        + pulp.lpSum(data.open_cost_stage2[j] * open_stage2[j] for j in data.stage2)
        + pulp.lpSum(
            data.cost_1_2[(i, j)] * flow_1_2[(i, j)]
            for i in data.stage1
            for j in data.stage2
        )
        + pulp.lpSum(
            data.cost_2_c[(j, r)] * flow_2_c[(j, r)]
            for j in data.stage2
            for r in data.consumers
        )
    ), "Total_Cost"

    # sum_j x_jr >= b_r, for all r in C
    for r in data.consumers:
        model += (
            pulp.lpSum(flow_2_c[(j, r)] for j in data.stage2) >= data.demand[r],
            f"Demand_{r}",
        )

    # sum_j x_ij <= V_i * x_i, for all i in M1
    for i in data.stage1:
        model += (
            pulp.lpSum(flow_1_2[(i, j)] for j in data.stage2)
            <= data.capacity_stage1[i] * open_stage1[i],
            f"Capacity_Stage1_{i}",
        )

    # sum_i x_ij <= W_j * y_j, for all j in M2
    for j in data.stage2:
        model += (
            pulp.lpSum(flow_1_2[(i, j)] for i in data.stage1)
            <= data.capacity_stage2[j] * open_stage2[j],
            f"Capacity_Stage2_Input_{j}",
        )

    # sum_r x_jr <= sum_i x_ij, for all j in M2
    for j in data.stage2:
        model += (
            pulp.lpSum(flow_2_c[(j, r)] for r in data.consumers)
            <= pulp.lpSum(flow_1_2[(i, j)] for i in data.stage1),
            f"Balance_Stage2_{j}",
        )

    start_time = time.time()

    if time_limit is not None:
        solver = pulp.PULP_CBC_CMD(timeLimit=time_limit, msg=False)
    else:
        solver = pulp.PULP_CBC_CMD(msg=False)

    model.solve(solver)

    solve_time = time.time() - start_time
    status = pulp.LpStatus[model.status]

    objective_value = pulp.value(model.objective)

    opened_stage1 = [
        i for i in data.stage1
        if pulp.value(open_stage1[i]) is not None and pulp.value(open_stage1[i]) > 0.5
    ]

    opened_stage2 = [
        j for j in data.stage2
        if pulp.value(open_stage2[j]) is not None and pulp.value(open_stage2[j]) > 0.5
    ]

    result_flow_1_2 = {}
    for i in data.stage1:
        for j in data.stage2:
            value = pulp.value(flow_1_2[(i, j)])
            if value is not None and value > 1e-7:
                result_flow_1_2[(i, j)] = value

    result_flow_2_c = {}
    for j in data.stage2:
        for r in data.consumers:
            value = pulp.value(flow_2_c[(j, r)])
            if value is not None and value > 1e-7:
                result_flow_2_c[(j, r)] = value

    return Solution(
        objective_value=objective_value,
        solve_time=solve_time,
        opened_stage1=opened_stage1,
        opened_stage2=opened_stage2,
        flow_1_2=result_flow_1_2,
        flow_2_c=result_flow_2_c,
    )


def save_solution(solution: Solution, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    summary = pd.DataFrame(
        [
            {
                "objective_value": solution.objective_value,
                "solve_time_seconds": solution.solve_time,
                "opened_stage1_count": len(solution.opened_stage1),
                "opened_stage2_count": len(solution.opened_stage2),
            }
        ]
    )

    summary.to_csv(os.path.join(output_dir, "summary.csv"), index=False)

    opened_stage1_df = pd.DataFrame({"id": solution.opened_stage1})
    opened_stage1_df.to_csv(os.path.join(output_dir, "opened_stage1.csv"), index=False)

    opened_stage2_df = pd.DataFrame({"id": solution.opened_stage2})
    opened_stage2_df.to_csv(os.path.join(output_dir, "opened_stage2.csv"), index=False)

    flow_1_2_df = pd.DataFrame(
        [
            {"i_id": i, "j_id": j, "flow": flow}
            for (i, j), flow in solution.flow_1_2.items()
        ]
    )
    flow_1_2_df.to_csv(os.path.join(output_dir, "flow_1_2.csv"), index=False)

    flow_2_c_df = pd.DataFrame(
        [
            {"j_id": j, "r_id": r, "flow": flow}
            for (j, r), flow in solution.flow_2_c.items()
        ]
    )
    flow_2_c_df.to_csv(os.path.join(output_dir, "flow_2_C.csv"), index=False)


def print_solution(solution: Solution) -> None:
    print(f"Total cost: {solution.objective_value}")
    print(f"Time: {solution.solve_time:.4f} seconds")

    print("\n")
    if solution.opened_stage1:
        for i in solution.opened_stage1:
            print(f"Opened stage 1 plants: {i}")

    print("\nOpened stage 2 plants:")
    if solution.opened_stage2:
        for j in solution.opened_stage2:
            print(f"  {j}")

    print("\nFlows from Stage 1 to Stage 2:")
    if solution.flow_1_2:
        for (i, j), flow in solution.flow_1_2.items():
            print(f"  {i} -> {j}: {flow:.2f}")

    print("\nFlows from Stage 2 to consumers:")
    if solution.flow_2_c:
        for (j, r), flow in solution.flow_2_c.items():
            print(f"  {j} -> {r}: {flow:.2f}")


def main() -> None:
    datasets = ["data/small", "data/medium", "data/large"]

    for data_dir in datasets:
        print(f"\n" + "="*50)
        print(f"Solution for dataset: {data_dir}")
        print("="*50)

        dataset_name = data_dir.split('/')[-1]
        
        output_dir = f"results/exact_{dataset_name}"

        data = read_input_data(data_dir)

        solution = solve_exact_milp(
            data=data,
            time_limit=3600, 
        )
        print_solution(solution)
        
        save_solution(solution, output_dir)

if __name__ == "__main__":
    main()