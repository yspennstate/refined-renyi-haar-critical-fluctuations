"""Interval certificate for the limiting variance at the balanced two-qubit threshold.
Python 3.10 or later. Standard library only. Run as python certify_variance.py.
"""
import json
from math import isqrt
from fractions import Fraction as F

# All interval endpoints have denominator B. Every elementary operation rounds out.
B=10**72
def need(q,what):
    if not q:raise ValueError(what)
def ceil(a,b):return -((-a)//b)
def pair(v):
    if isinstance(v,I):return v
    if isinstance(v,int):return I(v*B,v*B)
    raise TypeError(v)

class I:
    __slots__=('l','h')
    def __init__(self,l,h):
        need(l<=h,'backward interval')
        self.l,self.h=l,h
    def __add__(a,b):
        b=pair(b)
        return I(a.l+b.l,a.h+b.h)
    __radd__=__add__
    def __neg__(self):return I(-self.h,-self.l)
    def __sub__(a,b):return a+(-pair(b))
    def __rsub__(a,b):return pair(b)+(-a)
    def __mul__(a,b):
        b=pair(b)
        v=(a.l*b.l,a.l*b.h,a.h*b.l,a.h*b.h)
        return I(min(v)//B,ceil(max(v),B))
    __rmul__=__mul__
    def __truediv__(a,b):
        b=pair(b)
        need(b.l>0,'denominator')
        return a*I(B*B//b.h,ceil(B*B,b.l))
    def __rtruediv__(a,b):return pair(b)/a
    def absbound(a):return pair_raw(max(abs(a.l),abs(a.h)))
    def sq(a):
        r=a*a
        return I(max(0,r.l),r.h)
    def root(a):
        need(a.l>=0,'square root')
        m=isqrt(a.h*B)
        return I(isqrt(a.l*B),m+int(m*m<a.h*B))
    def zero(a):return a.l<=0<=a.h
    def show(a,digits):
        scale=10**digits
        def fmt(i):
            u,v=divmod(abs(i),scale)
            return ('-' if i<0 else '')+str(u)+'.'+str(v).zfill(digits)
        return [fmt(a.l*scale//B),fmt(ceil(a.h*scale,B))]
def pair_raw(x):return I(x,x)

# The endpoints are given by the companion paper's rational bracket.
low=4188812110056125841991849652147
P=I(low*(B//10**30),(low+1)*(B//10**30))
def square(p,N):
    # R is the normalized Fourier coefficient, J its order derivative.
    R=1+p
    J=pair(1)
    coefficients=[]
    for j in range(N+1):
        coefficients.append(R-p*J)
        if j==N:break
        z=p+j+1
        ratio=(p-j)/z
        R,J=R*ratio,J*ratio+R*(2*j+1)/z.sq()
    E=R.absbound()+J.absbound()/10
    # For j>=48, E[j+1] <= (j/(j+1))^7 E[j].
    tail=(50*E).sq()*(N*N)/12
    return coefficients,tail

def binomial(q,count):
    b,h=[pair(1)],[pair(0)]
    for i in range(count):
        b.append(b[i]*(q-i)/(2*(i+1)))
        h.append((h[i]*(q-i)+b[i])/(2*(i+1)))
    return b,h

def fourier(b,h,j,L):
    # T_l=|b_l|+|b_l'| at most halves after l>=5.
    a=sum(b[l]*b[l+j] for l in range(L+1))
    g=sum(h[l]*b[l+j]+b[l]*h[l+j] for l in range(L+1))
    T=b[L].absbound()+h[L].absbound()
    tail=T.sq()/(3*(2**j))
    err=I(-tail.h,tail.h)
    return a+err,g+err

def rectangle(p,N,L):
    b,h=binomial(p-1,L+2)
    a0,g0=fourier(b,h,0,L)
    a2,g2=fourier(b,h,2,L)
    M,D=a0-a2,g0-g2
    need(M.l>=B,'moment lower bound')
    b,h=binomial(p,N+L)
    coefficients=[]
    for j in range(N+1):
        a,g=fourier(b,h,j,L)
        coefficients.append((a*(1+p*D/M)-p*g)/M)
    T=[x.absbound()+y.absbound() for x,y in zip(b,h)]
    H=sum(T[l]/(2**l) for l in range(N+1))+T[N]/(3*2**N)
    # If j>N then |a_j|+|a_j'| <= T_N 2^(N-j) H.
    C=(1+p+p*D.absbound())*T[N]*H
    return coefficients,C.sq()*(3*N+4)/9

def certify(n=96,L=96):
    need(n>=48 and L>=5 and P.l>4*B and P.h<5*B,'parameters')
    sq,rs=square(P,n)
    rect,rr=rectangle(P,n,L)
    need(sq[1].zero() and rect[1].zero(),'cancellation of first mode')
    need((sq[2]+3*P.sq()/(P+2).sq()).zero(),'second square mode')
    terms=[]
    naive=pair(0)
    for j in range(2,n+1):
        q=pair(1)/(2**(j-1))
        x,y=rect[j],sq[j]/2
        terms.append(j*((1+q).sq()*(x-y).sq()+(1-q).sq()*(x+y).sq()))
        naive+=2*j*(x.sq()+y.sq())
    tail=8*(rr+rs/4)
    lower=sum(terms)
    result=I(lower.l,lower.h+tail.h)
    bound=((6*P.sq()/(P+2).sq()).sq())/16
    need(result.l>bound.h,'elementary positive lower bound')
    need(naive.l>result.h or result.l>naive.h+tail.h,'wrong independence not rejected')
    return result,dict(modes=n,series_cutoff=L,threshold=P.show(30),variance=result.show(21),standard_deviation=result.root().show(18),
        full_tail_upper=tail.show(28)[1],four_modes_2_through_5=[x.show(15) for x in terms[:4]],incorrect_independence_partial=naive.show(12),lower_bound=bound.show(12))

def checks():
    def enclose(a,v):need(F(a.l,B)<=v<=F(a.h,B),'rational enclosure')
    for u,v in [(0,2),(-9,7),(5,11),(-1,71),(2937,133)]:
        x=pair(u)/v
        y=F(u,v)
        enclose(x,y)
        enclose(x.sq(),y*y)
        enclose((x-2)*(3-x),(y-2)*(3-y))
        enclose((x+3)/13,(y+3)/13)
    a,info=certify()
    b,_=certify(60,52)
    need(a.l<=b.h and b.l<=a.h,'independent truncations')
    return info

if __name__=='__main__':
    print(json.dumps(checks(),indent=2))

