## first task
push

num_fingers = 1

## second task
Lifting to a certain height (yani cube başlangıçta 0 0 0 da bu da kolaya benziyor)

num_fingers = 2 veya 3

önce sadece olduğu yerden yukarı train yani random x,y,z var ve goal x,y, z+1 mesela

## How to run
### TODOS:
* Check sample pre-trained model's performance and test it over 4 tasks
* Check parameters in the paper
* Grid search on the model with alternative parameters
* If improved report the result
* Test with alternative 2 more models and any other model different then baselines. (Such as https://github.com/andyzeng/visual-pushing-grasping)


* Training

      python train_pushing_a2c.py
      
  This will create checkpoint files and will return the following in the end:
  
        ---------------------------------
      | explained_variance | -0.00565 |
      | fps                | 60       |
      | nupdates           | 1        |
      | policy_entropy     | 12.8     |
      | total_timesteps    | 120      |
      | value_loss         | 3.89e+03 |
      ---------------------------------

* See in action: (Check this warning: Loading a model without an environment, this model cannot be trained until it has a valid environment.)

      python view_pushing_a2c.py
    
  This starts the simulation and actions. It returns something like following in the end:
  
        Version = 4.1 INTEL-12.10.22
        Vendor = Intel Inc.
        Renderer = Intel(R) HD Graphics 6000
        b3Printf: Selected demo: Physics Server
        startThreads creating 1 threads.
        starting thread 0
        started thread 0 

* Evaluation

      python evaluate_policy.py --initial_pose --goal_pose output.txt
 
 This will return Accumulated reward for the set task/difficulty level. (Different policies may be used for different tasks.)
 
 Sample training data evaluation (trained for pushing):  RRC's model?
 * accumulated reward for pushing: 229
 * for level 2: Accumulated reward: -1126
 
 800 000 version:
 * accumulated reward level 1: 108.215
