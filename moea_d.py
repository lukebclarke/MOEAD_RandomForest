#Pymoo
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.optimize import minimize
from pymoo.problems import get_problem
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.visualization.scatter import Scatter 
from pymoo.core.problem import Problem
from pymoo.visualization.pcp import PCP
from pymoo.algorithms.moo.nsga3 import NSGA3

#Indicators
from pymoo.indicators.gd import GD
from pymoo.indicators.igd import IGD
from pymoo.indicators.hv import HV
from pymoo.util.running_metric import RunningMetricAnimation
import scipy.stats as stats
from scipy.stats import randint
import statistics
import matplotlib.pyplot as plt 

#Data Processing
import pandas as pd
import numpy as np
import random

#Modelling
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from scipy.stats import qmc

class SurrogateProblem(Problem):
    #Surrogate problem evaluates by using a model prediction, rather than finding exact values

    def __init__(self, n_var, n_obj, original_problem, num_samples_train=1000, num_samples_retrain=500, threshold_fraction=0.25, initial_diversity_percent=0.1, diversity_decay_constant=1000):
        super().__init__(n_var=n_var, n_obj=n_obj, xl=0.0, xu=1.0) #Random forests are slow for elementwise evaluation
        self.original_problem = original_problem
        self.num_samples = num_samples_train
        self.max_samples = num_samples_retrain #Used to focus training on newer data
        self.threshold_fraction = threshold_fraction

        self.initial_diversity_percent = initial_diversity_percent
        self.diversity_percent = initial_diversity_percent
        self.diversity_decay_constant = diversity_decay_constant

        self.eval_count = 0 #Used for testing
        self.real_function_evals = 0

        #Generates training samples
        raw_samples_X, raw_samples_F = self.GetLHSProblemSamples()
        self.X_train, self.X_test, self.F_train, self.F_test = self.FormatData(raw_samples_X, raw_samples_F)

        self.x_new = []
        self.f_new = []

        self.recent_evaluations = []
        self.current_threshold = 1000000

        #Trains and saves model
        self.model = self.CreateModel(self.X_train, self.F_train)

    def _evaluate(self, x, out, *args, **kwargs):
        #Tracks how many surrogate evaluations are made
        self.eval_count += len(x) if x.ndim > 1 else 1
        if self.eval_count % 500 == 0:
            #Retrains model and calculates how diverse the model should be every 500 iterations
            self.X_train = np.vstack([self.X_train, self.x_new])
            self.F_train = np.vstack([self.F_train, self.f_new])
            self.x_new = []
            self.f_new = []
            
            self.RetrainModel()
            self.CalculateThreshold()

            #Samples large amount of search space at first, then reduces overtime
            self.diversity_percent = max(0.05, self.initial_diversity_percent * np.exp(-self.real_function_evals / self.diversity_decay_constant))
        
        #Function values are not calculated exactly for a surrogate problem - they are predicted using the model
        F_pred = self.model.predict(x)
        #Keeps track of recent solutions
        for i in range(len(F_pred)): 
            self.recent_evaluations.append(F_pred[i])

        for i, f_pred in enumerate(F_pred):
            #If the solution is promising (e.g. below a certain threshold)
            #Also does manual checks every so often for diversity
            if np.sum(f_pred) <= self.current_threshold or random.uniform(0,1) <= self.diversity_percent:
                #Then calculate actual soluiton
                actual_solution = self.original_problem.evaluate(x[i])
                F_pred[i] = actual_solution

                self.real_function_evals += 1

                #Values can be used to retrain model
                # self.x_new.append(x[i].reshape(1, -1))
                # self.f_new.append(actual_solution.reshape(1, -1))
                self.x_new.append(x[i])
                self.f_new.append(actual_solution)
        
        out["F"] = np.atleast_2d(F_pred)

    def CalculateThreshold(self):
        #Takes the top fraction of solutions (e.g. 25%) to define the threshold of when a solution is considered 'promising'
        self.recent_evaluations = self.recent_evaluations[-self.max_samples:]
        
        F_array = np.vstack(self.recent_evaluations) 
        scores = np.sum(F_array, axis=1)

        top_fraction = self.threshold_fraction
        n_eval = max(1, int(top_fraction * len(scores)))

        #Finds the value of the x highest solution
        top_index = np.argsort(scores)[n_eval] 

        #Sets the threshold to beat
        self.current_threshold = scores[top_index]
    
    def CreateModel(self, X, F):
        #Trains the regression forest (X and F should be in appropiate format)
        print("Training forest...")
        #TODO: Tune these values
        regressor = RandomForestRegressor(n_estimators=300, oob_score=True, max_depth=10) #TODO: OOB_Score?
        regressor.fit(X, F)
        print("Forest trained")

        return regressor
    
    def RetrainModel(self):
        X = self.X_train[-self.max_samples:]
        F = self.F_train[-self.max_samples:]

        self.X_train, self.X_test, self.F_train, self.F_test = train_test_split(
            self.X_train, self.F_train, test_size=0.2
        )

        self.model.fit(self.X_train, self.F_train)

        self.EvaluateForest()

        #TODO: Print metrics

    def GetSimpleRandomProblemSamples(self):
        #Generates a set of random samples that can be used to train a model
        X = np.random.uniform(self.xl, self.xu, (self.num_samples, self.n_var))
        F = np.array([self.original_problem.evaluate(x) for x in X])
        self.real_function_evals += self.num_samples #Tracks the number of real function evaluation

        return X, F

    def GetLHSProblemSamples(self):
        #Generates a set of random samples that can be used to train a model using LHS sampling
        sampler = qmc.LatinHypercube(d=self.n_var)
        X = np.array(sampler.random(n=self.num_samples))
        F = np.array([self.original_problem.evaluate(x) for x in X])
        self.real_function_evals += self.num_samples #Tracks the number of real function evaluation

        return X, F

    def FormatData(self, raw_X, raw_F):
        ###Ensures the data is in the correct format for training the random forest

        #Converts to numpy array
        X = np.array(raw_X)
        F = np.array(raw_F)

        #Reshape into appropiate format
        X = X.reshape(-1, self.n_var)
        F = F.reshape(-1, self.n_obj)

        # Split the data into training and test sets (80/20)
        X_train, X_test, F_train, F_test = train_test_split(X, F, test_size=0.2)

        return X_train, X_test, F_train, F_test
    
    def EvaluateForest(self):
        #Gets evaluation metrics for random forest
        F_pred = self.model.predict(self.X_test)

        mse = mean_squared_error(self.F_test, F_pred)
        # print("Mean Squared Error: ", mse)

        return mse

        #TODO: Add more random forest evaluation metrics

###############################################
###EVALUATION##################################
###############################################

def GetGDs(results, pf):
    ###Measures distance from solution to Pareto front
    GDs = []
    ind = GD(pf)

    for res in results:
        GDs.append(ind(res.F))

    return GDs

def GetIGDs(results, pf):
    ###Measures Inverted Generational Distance
    IGDs = []
    ind = IGD(pf)

    for res in results:
        IGDs.append(ind(res.F))

    return IGDs

def GetHypervolume(results, ref_point):
    HVs = []
    ind = HV(ref_point=ref_point)

    for res in results:
        Fs = np.array(res.F)
        HVs.append(ind(Fs))

    print(HVs)
    return HVs

def GetHV_Period(title, results):
    #Finds the HyperVolume and plots graph over a period
    gen_results = []
    n_evals = []

    for i in range(len(results)):
        #Add a new list for results within the run
        gen_results.append([])
        n_evals.append([])
        run_results = results[i]
        for g in run_results.history:
            if hasattr(g, "pop") and g.pop is not None:
                gen_results[i].append(g.pop.get("F"))
                n_evals[i].append(g.evaluator.n_eval)
    
    F_all = np.vstack([F for run in gen_results for F in run])
    ref_point = np.max(F_all, axis=0) * 1.2
    ind = HV(ref_point=ref_point)

    HVs = []
    for i in range(len(gen_results)):
        HVs.append([])
        for gen in gen_results[i]:
            HVs[i].append(ind(gen))

    plt.figure(figsize=(8, 6))
    for i in range(len(HVs)):   
        plt.plot(n_evals[i], HVs[i])
    plt.title(title)
    plt.xlabel("Function Evaluations")
    plt.ylabel("Hypervolume")
    plt.show()


def GetHVRefPoint(alg1_results, alg2_results):
    #Finds a reference point that is slightly worse than all solutions
    F1 = np.vstack([res.F for res in alg1_results])
    F2 = np.vstack([res.F for res in alg2_results])

    combined = np.vstack([np.array(F1), np.array(F2)])
    ref_point = np.max(combined, axis=0) * 1.2

    return ref_point

def GetRunningMetric(results):
    for res in results:
        running = RunningMetricAnimation(
                                n_plots=3,
                                delta_gen=200,
                                key_press=False,
                                do_show=True)
        
        for run in res.history:
            running.update(run)

def WilcoxonTest(test_name, metric_name, alg1_results, alg2_results, f):
    stat, p_value = stats.wilcoxon(alg1_results, alg2_results)

    print("=====================================")
    print(test_name)
    print(f"Wilcoxon Stat: {stat}")
    print(f"P-Value: {p_value}")

    f.write("=====================================\n")
    f.write(f"{test_name}\n")
    f.write(f"Wilcoxon Stat: {stat}\n")
    f.write(f"P-Value: {p_value}\n")

    if (p_value < 0.05):
        print("There is a significant difference between algorithms based on this metric")
        f.write("There is a significant difference between algorithms based on this metric\n")
    else:
        print("There is no significant difference between algorithms based on this metric")
        f.write("There is no significant difference between algorithms based on this metric\n")
        #Sometimes one algorithm performs better, sometimes another performs better
    print("=====================================")
    f.write("=====================================\n")

    # Compute paired differences (alg2 - alg1)
    differences = np.array(alg2_results) - np.array(alg1_results)

    # Plot the paired differences
    plt.figure(figsize=(8,5))
    plt.bar(range(1, len(differences)+1), differences, color="skyblue")
    plt.axhline(0, color="red", linestyle="--", label="No Difference")
    plt.xlabel("Run")
    plt.ylabel("Difference (MOEA/DF - MOEA/D)")
    plt.title(f"Paired {metric_name} Differences Between MOEA/D and MOEA/DF")
    plt.legend()
    plt.show()

###############################################
###VISUALISATION################################
###############################################

def PlotParetoFront_LargeObjective(results, plot_title):
    ####Plots the Pareto front for problems with a large number of objectives
    plot_name = f"{plot_title} Pareto Front"

    plot = Scatter(tight_layout=True, title=plot_name)

    #Add each result to the plot
    for i in range(len(results)):
        plot.add(results[i].F)

    plot.show()

def PlotParetoFrontSet(results, plot_title, angle, pf=None):
    ###Plots several pareto fronts from a set of results (overlayed onto one graph)

    plot_name = f"{plot_title} Pareto Front"
    plot = Scatter(title=plot_name, angle=angle, legend=True)

    #Add each result to the plot
    for i in range(len(results)):
        plot.add(results[i].F)

    #If PF provided
    if pf is not None:
        plot.add(pf, color="black", alpha=0.3, linewidth=2, marker="^", s=10, label="True Pareto Front")

    plot.show()

def PlotParallelCoordinates(results, plot_title, original_problem, ref_dirs):
    plot_name = f"{plot_title} Pareto Front"
    plot = PCP(title=plot_name, legend=True)

    for i in range(len(results)):
        plot.add(results[i].F)

    #If PF provided
    # if original_problem is not None:
    #     pf = GetActualPF(original_problem, ref_dirs)
    #     plot.add(pf, color="black", label="True Pareto Front")

    plot.show()


def GenerateBoxPlot(values, labels, plot_title):
    fig, ax = plt.subplots()
    ax.set_ylabel('Indicator Value')

    bplot = ax.boxplot(values,
                    patch_artist=True,  #
                    tick_labels=labels)  

    plt.title(plot_title)
    plt.show()

#######################################################
####ALGORITHMS#########################################
#######################################################

def GetResultsMOED(num_iterations, ref_dirs, p_type, n_var, n_obj, seeds, generation_termination):
   ###Applies the chosen algorithm to a given problem for several runs, outputting a set of results
    #This method assumes that we are always minimising
    results = []
    number_evaluations = []

    for i in range(num_iterations):
        algorithm = MOEAD( #REPORT: Justify these parameters
        ref_dirs,
        n_neighbors=15,
        prob_neighbor_mating=0.7,
        seed=seeds[i],
        save_history=True
        )

        original_problem = get_problem(p_type, n_var=n_var, n_obj=n_obj)

        res = minimize(
            original_problem,
            algorithm,
            ('n_gen', generation_termination),
            verbose=False,
            seed=seeds[i]
        )

        results.append(res)

        n_evals = np.array([e.evaluator.n_eval for e in res.history])
        number_evaluations.append(n_evals)

        real_evals = np.sum(number_evaluations)

    return results, number_evaluations, real_evals

def GetResultsNSGAIII(num_iterations, ref_dirs, p_type, n_var, n_obj, seeds, generation_termination):
   ###Applies the chosen algorithm to a given problem for several runs, outputting a set of results
    #This method assumes that we are always minimising
    results = []
    number_evaluations = []

    for i in range(num_iterations):
        algorithm = NSGA3( #REPORT: Justify these parameters
        ref_dirs,
        seed=seeds[i]
        )

        original_problem = get_problem(p_type, n_var=n_var, n_obj=n_obj)

        res = minimize(
            original_problem,
            algorithm,
            ('n_gen', generation_termination),
            verbose=False,
            seed=seeds[i],
            save_history=True
        )

        results.append(res)
        
        n_evals = np.array([e.evaluator.n_eval for e in res.history])
        number_evaluations.append(n_evals)

        real_evals = np.sum(number_evaluations)

    return results, number_evaluations, real_evals


def GetResultsMOED_Forest(num_iterations, ref_dirs, p_type, n_var, n_obj, seeds, generation_termination):
    ###Applies the chosen algorithm to a given problem for several runs, outputting a set of results
    #This method assumes that we are always minimising
    results = []
    number_evaluations = []

    for i in range(num_iterations):
        algorithm = MOEAD( #REPORT: Justify these parameters
        ref_dirs,
        n_neighbors=15,
        prob_neighbor_mating=0.7,
        seed=seeds[i],
        save_history=True
        )

        original_problem = get_problem(p_type, n_var=n_var, n_obj=n_obj)
        surrogate_problem = SurrogateProblem(
            n_var, n_obj, 
            original_problem, 
            num_samples_train=1000, 
            num_samples_retrain=400, 
            threshold_fraction=0.3,
            initial_diversity_percent=0.9,
            diversity_decay_constant=5000
        )

        res = minimize(
            surrogate_problem,
            algorithm,
            ('n_gen', generation_termination), #TODO: Change back to 200
            verbose=False,
            seed=seeds[i]
        )

        results.append(res)

        n_evals = np.array([e.evaluator.n_eval for e in res.history])
        number_evaluations.append(n_evals)

        real_evals = surrogate_problem.real_function_evals

    return results, number_evaluations, real_evals 

def IterateProblems():
    ###Loops through a range of variable numbers, objective numbers, and problems

    num_iterations = 10
    generation_termination = 50

    n_var_opts = [5, 10, 100]
    n_obj_opts = [3, 5, 10] 
    p_type_to_angle = {
        "dtlz3": (45, 45),
        "dtlz4": (45, 45),
        "dtlz6": (20, 20),
        "dtlz7": (45, 45)
    }

    #Creates a file for storing results
    f = open("results.txt", "w")

    for n_var in n_var_opts:
        for n_obj in n_obj_opts:
            for p_type, angle in p_type_to_angle.items():

                p_type = "dtlz4"
                n_var = 100
                n_obj = 3
          
                #Generates random seeds - each algorithm will use the same seed
                seeds = np.random.randint(0, 10000, size=num_iterations)
                seed_list = seeds.tolist()

                #Checks that the problem is possible (more objective variables than decision)
                if n_var < n_obj:
                    print(f"Problem: {p_type}\nNum Variables:{n_var}\nNum Objectives: {n_obj}")
                    print("Problem cannot execute - fewer decision variables than objective variables ")
                    f.write(f"Problem: {p_type}\nNum Variables:{n_var}\nNum Objectives: {n_obj}\n")
                    f.write("Problem cannot execute - fewer decision variables than objective variables \n")
                    continue

                #Creates title for graphing
                desc = f"{p_type.upper()}: {n_var} Decision Variables with {n_obj} Objectives"

                #Creates the reference directions (for decomposition)
                if n_obj == 10:
                    #Too computationally intensive to use 12 partitions with 10 objectives
                    ref_dirs = get_reference_directions("das-dennis", n_obj, n_partitions=3)
                else:
                    ref_dirs = get_reference_directions("das-dennis", n_obj, n_partitions=12)

                #Run using normal MOEA/D
                original_problem = get_problem(p_type, n_var=n_var, n_obj=n_obj)

                #Gets original Pareto front (if defined for the problem)
                if (p_type == "dtlz3" or p_type == "dtlz4") and n_obj <= 3:
                    original_pf = original_problem.pareto_front(ref_dirs)
                elif (p_type == "dtlz7" or p_type == "dtlz6") and n_obj <= 3:
                    original_pf = original_problem.pareto_front()
                else:
                    original_pf = None

                #Gets results from the algorithms
                print(f"Running algorithms for {desc}")
                f.write(f"Running algorithms for {desc}\n")
                moead_results, moead_neval, moead_real_evals = GetResultsMOED(num_iterations, ref_dirs, p_type, n_var, n_obj, seed_list, generation_termination)
                moead_f_results, moead_f_neval, moead_f_real_evals = GetResultsMOED_Forest(num_iterations, ref_dirs, p_type, n_var, n_obj, seed_list, generation_termination)
                nsga3_results, nsga3_neval, nsga3_real_evals = GetResultsNSGAIII(num_iterations, ref_dirs, p_type, n_var, n_obj, seed_list, generation_termination)

                if original_pf is not None:
                    PlotParetoFrontSet(moead_results, f"{desc} - MOEA/D", angle, original_pf)
                    PlotParetoFrontSet(moead_f_results, f"{desc} - MOEA/DF", angle, original_pf)

                    #TODO: Calculate PF using NSGA for higher objectives
                    moead_GD = GetGDs(moead_results, original_pf)
                    moead_IGD = GetIGDs(moead_results, original_pf)

                    moead_f_GD = GetGDs(moead_f_results, original_pf)
                    moead_f_IGD = GetIGDs(moead_f_results, original_pf)

                    nsga3_GD = GetGDs(nsga3_results, original_pf)
                    nsga3_IGD = GetIGDs(nsga3_results, original_pf)

                    #GD
                    GenerateBoxPlot([moead_GD, moead_f_GD, nsga3_GD], ["MOED", "MOED-F", "NSGA-III"], f"GDs for {desc}")
                    WilcoxonTest(f"{desc} Wilcoxon Test for GD", "GD", moead_GD, moead_f_GD, f)

                    #IGD
                    GenerateBoxPlot([moead_IGD, moead_f_IGD, nsga3_IGD], ["MOED", "MOED-F", "NSGA-III"], f"IGDs for {desc}")
                    WilcoxonTest(f"{desc} Wilcoxon Test for IGD", "IGD", moead_IGD, moead_f_IGD, f)

                    print("\n=====================================")
                    print("Median GD:")
                    print(f"MOEA/D: {statistics.median(moead_GD)}")
                    print(f"MOEA/DF: {statistics.median(moead_f_GD)}")
                    print(f"NSGA-III: {statistics.median(nsga3_GD)}")
                    print("=====================================\n")

                    print("\n=====================================")
                    print("Median IGD:")
                    print(f"MOEA/D: {statistics.median(moead_IGD)}")
                    print(f"MOEA/DF: {statistics.median(moead_f_IGD)}")
                    print(f"NSGA-III: {statistics.median(nsga3_IGD)}")
                    print("=====================================\n")

                    f.write("\n=====================================\n")
                    f.write("Median GD:\n")
                    f.write(f"MOEA/D: {statistics.median(moead_GD)}\n")
                    f.write(f"MOEA/DF: {statistics.median(moead_f_GD)}\n")
                    f.write(f"NSGA-III: {statistics.median(nsga3_GD)}\n")
                    f.write("=====================================\n\n")

                    f.write("\n=====================================\n")
                    f.write("Median IGD:\n")
                    f.write(f"MOEA/D: {statistics.median(moead_IGD)}\n")
                    f.write(f"MOEA/DF: {statistics.median(moead_f_IGD)}\n")
                    f.write(f"NSGA-III: {statistics.median(nsga3_IGD)}\n")
                    f.write("=====================================\n\n")

                elif n_obj <= 3:
                    PlotParetoFrontSet(moead_results, desc, angle, None, None)
                else:
                    #Don't plot Pareto front for large objective problems
                    pass
                    
                #Calculates metrics don't need a Pareto front
                ref_point = GetHVRefPoint(moead_results, moead_f_results)

                moead_HV = GetHypervolume(moead_results, ref_point)
                moead_f_HV = GetHypervolume(moead_f_results, ref_point)
                nsga3_HV = GetHypervolume(nsga3_results, ref_point)

                #HVs
                GenerateBoxPlot([moead_HV, moead_f_HV, nsga3_HV], ["MOED", "MOED-F", "NSGA-III"], f"HVs for {desc}")
                WilcoxonTest(f"{desc} Wilcoxon Test for HV", "HV", moead_HV, moead_f_HV, f)

                print("\n=====================================")
                print("Number of function evaluations per algorithm:")
                print(f"MOEA/D: {moead_real_evals}")
                print(f"MOEA/DF: {moead_f_real_evals}")
                print(f"NSGA-III: {nsga3_real_evals}")
                print("=====================================\n")

                print("\n=====================================")
                print("Median HyperVolume:\n")
                print(f"MOEA/D: {statistics.median(moead_HV)}")
                print(f"MOEA/DF: {statistics.median(moead_f_HV)}")
                print(f"NSGA-III: {statistics.median(nsga3_HV)}")
                print("=====================================\n")

                f.write("\n=====================================\n")
                f.write("Number of function evaluations per algorithm:\n")
                f.write(f"MOEA/D: {moead_real_evals}\n")
                f.write(f"MOEA/DF: {moead_f_real_evals}\n")
                f.write(f"NSGA-III: {nsga3_real_evals}\n")
                f.write("=====================================\n\n")

                f.write("\n=====================================\n")
                f.write("Median HyperVolume:\n")
                f.write(f"MOEA/D: {statistics.median(moead_HV)}\n")
                f.write(f"MOEA/DF: {statistics.median(moead_f_HV)}\n")
                f.write(f"NSGA-III: {statistics.median(nsga3_HV)}\n")
                f.write("=====================================\n\n")

                #These may have different HyperVolume values
                #Show the convergence of HV overtime
                #Too expensive to compute for large objectives
                if n_obj <= 3:
                    GetHV_Period(f"{desc} - MOEA/D HyperVolume Convergence", moead_results)
                    GetHV_Period(f"{desc} - MOEAD/F HyperVolume Convergence", moead_f_results)

IterateProblems()