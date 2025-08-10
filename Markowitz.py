# -*- coding: utf-8 -*-
"""
Created on Thu Aug  7 11:41:23 2025

@author: Youssef
"""

"""
le principe du modele est d'ptimiser un porte feuille par le rendement attendu et le risque 
par lescart type ou la variance
principe est la diverstification
"""

import numpy as np
#calcul numerique
import pandas as pd
##pour manipuler les donnees
import matplotlib.pyplot as plt 
#visualisation de graphique
import cvxopt as opt
#permet de resoudre des problemes quadratique
from cvxopt import blas, solvers
#blas pour les calculs matriciels
#solvers resolution probleme doptimisation quadratique

solvers.options['show_progress']= False
#desactive laffichage de la progression du solveur doptimisation quadratique de la bib cvxopt
#pour la clarte de la sortie

#parametre
np.random.seed(100)
#genere des nombres aleatoire entre 0 et 100
n_assets=4
n_obs=1000


#generer des rendements simules
return_vec= np.random.randn(n_assets, n_obs)
"""
genere une matrice de rendemenet simule appele return_vec
np.random.randn(n_assets, n_obs) creer une matrice de taille n_assets x n_obs
avec distribution normale stabdard moyenne 0 et ecart type=0
"""
"""
returns matrice des rendements globale
le rendement attendu cible que le porte feuille doit atteindre 
"""
#fonction pour calculer les poids optimaux
def optimal_portfolio(returns, target_return):
    n = len(returns)
    """
    calcul la longeur de la premiere dim de la matrice returns 
    ca retourne n assets etant le nb de ligne dans la matrice 
    """
    returns = np.asmatrix(returns) #convertit la matrice returnsinitialement un tablezu NumPy en une matrice au format cvxopt
    P=opt.matrix(np.cov(returns)) #matrice des covariance
    #convertit la matrice returns au format cvxopt.matrix
    #np.asmatrix transforme un tableau NumPy en une matrice 2D
    #le calcul de la covariance ou la resolution via solvers.qp et non des tableaux NumPy standards
    q= opt.matrix(np.zeros(n)) #vecteur nul 
    G=opt.matrix(-np.eye(n)) #contrainte poid positif
    #objectif minimiser 0.5*w(transpose)*matriceCov*w
    #np.eye(n) creer une matrice identite de taille n , en ajoutant - on obtient -1 au lieu des 1
    h=opt.matrix(0.0,(n,1)) #contrainte des poids=1
    #creer vecteur nul (matrice colonne)
    #imposer la non negativite des poids w>=0
    #Gw<=h
    #les poids des actifs dans le portefeuille sont non negatifs il nya apas de vente a decouvert
    A= opt.matrix(1.0,(1,n))
    #somme des poids=1
    #vecteur (matrice ligne avec des 1 sur toute la ligne)
    b= opt.matrix(1.0)
    mu = opt.matrix(np.mean(returns, axis=1)) #rendement attendu pour maximiser le portefeuille
    #moyenne des rendement pour chaque actif
    #axis=1 c-a-d sur toutes les periodes de chaque actif 
    A=opt.matrix(np.vstack((np.one(n),mu.T)))
    """
    np.ones(n) matrice ligne a n colonnes toutes =1
    mu.T transposee du vecteur mu
    np.stacks empile deux vecteurs 
    """
    b=opt.matrix([1.0, target_return])
    #liste qui contient que la somme=1
    #le target return ca va etre le resultat de la multiplication des lignes colones dans la matrice en haut
    
    #resoudre probleme doptimisation
    try:
        weights=solvers.qp(P, q, G, h, A, b)['x'] 
        #resout un probleme d'optimisation quadratique
        #['x'] extrait les poids optimaux du portefeuille
        return np.asarray(weights),np.sqrt(np.dot(P,weights))[0,0]
        #np.asarray(weights) le convertit en tableau pour faciliter les calculs ulterieurs
        #np.sqrt(np.dot(P,weights))[0,0] calcul lecart type(volatilite du portefeuille)
        #np.dot(P,weight multiplie la matrice de covariance P par les poids
    except ValueError: #capture lexpression
        return None, None
    
    #generer la frontiere efficiente
    mus=np.linspace(-0.1,0.3,50) #plage de rendements cibles///50 valeurs regulierement espacees entre 0.3 et -0.1
    risks=[] #pour stocker les ecarts type
    weight_list=[] #initialise les allocations dactifs maximales
    
    for mu in mus:   #mus la liste des mu
        w, risk= optimal_portfolio(return_vec, mu)
        if w is not None:
            weight_list.append(w)
            risks.append(risk)
            
    #visualisation
    plt.figure(figsize=(10,6))
    plt.plot(risks, mus, 'b-o', label='Frontiere efficiente')
    plt.xlabel('Risque (ecart-type')
    plt.ylabel('rendement attendu')
    plt.title('frontiere efficiente de Markowitz')    
    plt.legend()
    plt.grid(True)
    plt.show()
    
    #affichagepour un portefeuille spe
    target_mu=0.1
    weights, risk=optimal_portfolio(return_vec, target_mu)
    if weights is not None:
        print(f"Portefeuille pour un rendement cible de {target_mu}:")
        print(f"poids: {weights.flatten()}")
        print(f"Risque ( ecart-type): {risk:.4f}")
        










