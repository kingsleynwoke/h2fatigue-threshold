// Small-strain J2 residual and lower triangle of B^T C B in natural band order.
// BoundaryLayerModel supplies the B-bar operator and positive integration weights.
// The first polar ring has a repeated node. Include every local pair for a
// repeated global diagonal, even when the local indices are different.
#include <cmath>
#include <algorithm>
extern "C" void assemble(int ng, int width, double mu, double bulk, double H,
 double yield, const int* dofs, const int* free_mask, const double* B,
 const double* weights, const double* g, const double* u,
 const double* ep, const double* back, double* R, double* A,
 double* stress, double* ep1, double* back1, double* psi, int mode) {
 for(int t=0;t<ng;++t) {
    auto D=dofs+8*(t/4);
    auto b=B+32*t;
    double e[4]={},x[4],s[4],elastic[4],eps[4];
    for(int k=0;k<4;++k){
        for(int i=0;i<8;i++) e[k]+=b[8*k+i]*u[D[i]];
        eps[k]=e[k]-ep[t*4+k];
    }
    const double tr=eps[0]+eps[1]+eps[2];
    for(int k=0;k<4;k++){
        s[k]=(k<3 ? 2*mu*(eps[k]-tr/3.) : mu*eps[k]);
        x[k]=s[k]-back[4*t+k];
    }
    const double norm2=x[0]*x[0]+x[1]*x[1]+x[2]*x[2]+2*x[3]*x[3];
    const double seq=std::sqrt(1.5*norm2);
    const bool plastic=seq>yield;
    const double mult=plastic ? (seq-yield)/((3*mu+H)*seq) : 0.;
    const double reduction=3*mu*mult;
    for(int k=0;k<4;k++){
        s[k]+= (k<3 ? bulk*tr:0.) - reduction*x[k];
        if(mode==2) {
            stress[4*t+k]=s[k];
            ep1[4*t+k]=ep[4*t+k]+mult*(k<3?1.5:3.)*x[k];
            back1[4*t+k]=back[4*t+k]+H*mult*x[k];
            elastic[k]=e[k]-ep1[4*t+k];
        }
    }
    if(mode==2) {
        double trace=elastic[0]+elastic[1]+elastic[2], dev=.5*elastic[3]*elastic[3];
        for(int k=0;k<3;++k) dev+=(elastic[k]-trace/3)*(elastic[k]-trace/3);
        psi[t]=.5*bulk*std::pow(std::max(trace,0.),2)+mu*dev;
        continue;
    }
    double weight=weights[t]*g[t];
    for(int i=0;i<8;++i) {
        if(!free_mask[D[i]]) continue;
        R[D[i]]+=weight*(b[i]*s[0]+b[8+i]*s[1]+b[16+i]*s[2]+b[24+i]*s[3]);
        if(mode==0) continue;
        const double vol=b[i]+b[8+i]+b[16+i];
        const double fac=2*mu*(1-reduction);
        const double z=plastic ? 2*mu*(1/(1+H/(3*mu))-reduction)*
             (x[0]*b[i]+x[1]*b[8+i]+x[2]*b[16+i]+x[3]*b[24+i])/norm2 : 0.;
        double c[4];
        for(int k=0;k<4;++k)
            c[k]=weight*((k<3?bulk*vol+fac*(b[8*k+i]-vol/3.):.5*fac*b[8*k+i])-z*x[k]);
        double* col=A+width*D[i];
        for(int j=0;j<8;++j)
            if(D[j]>=D[i] && free_mask[D[j]])
                col[D[j]-D[i]]+=c[0]*b[j]+c[1]*b[8+j]+c[2]*b[16+j]+c[3]*b[24+j];
    }
 }
}
